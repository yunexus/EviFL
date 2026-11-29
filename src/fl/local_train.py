"""Local training of one hospital in one round (the same code is used by the Flower client and by the replay).

The random state depends only on (training seed, round, hospital): at the start of every call all random generators
(Python / NumPy / PyTorch CPU and GPU) are reset with round_seed(seed, round, hospital index); the torch.Generator used
for shuffling and data augmentation is initialised from it, and the optimiser is created anew in every round. Given
(received global model, the hospital's training data, training seed, round, hospital), the update of the round is
therefore fully determined and can be re-run on its own in another process. When several hospitals train in turn in
the same process, the random numbers used by one do not affect the next.

state_hash(state_dict): parameters are sorted by name and the name, dtype, shape and raw bytes of every tensor are fed
into SHA-256. The training log records the hash of the received global model and of the submitted update; the replay
compares these hashes (bitwise identity).
"""
import hashlib
import math

import torch
import torch.nn.functional as F
from monai.losses import DiceLoss

from model import build_unet
from train_central import AMP_DTYPE, augment, check_finite, set_seed, to_input


def round_seed(seed: int, server_round: int, site_index: int) -> int:
    """Random seed of a hospital in a round: seed x 1000 + round x 10 + hospital index (no collisions for rounds < 100 and hospitals < 10)."""
    assert 0 <= site_index < 10 and 0 < server_round < 100
    return int(seed) * 1000 + int(server_round) * 10 + int(site_index)


def round_lr(base_lr, server_round, num_rounds):
    """Cosine-decayed learning rate: base_lr in round 1, then decreasing along a cosine curve over the rounds."""
    return base_lr * 0.5 * (1 + math.cos(math.pi * (server_round - 1) / num_rounds))


def state_hash(state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        t = state[k].detach().cpu().contiguous()
        h.update(f"{k}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def local_train(global_state: dict, images, masks, *, seed: int, server_round: int, site_index: int,
                num_rounds: int, lr: float, local_epochs: int, batch_size: int, where: str = "", device=None):
    """images (N,H,W,3) uint8, masks (N,H,W) uint8. Returns (new state_dict on the CPU, dict with training information).

    The data can be kept entirely on the GPU (if device is not given, training runs on the device of the data) or in
    host memory with device="cuda": then every batch is taken from host memory with the same shuffled order and moved
    to the GPU (BraTS does not fit on the GPU). The random generator, batch order and augmentation all live on device,
    so both placements give bitwise-identical results (tests/test_local_train_device.py)."""
    rs = round_seed(seed, server_round, site_index)
    set_seed(rs)
    device = torch.device(device) if device is not None else images.device
    model = build_unet().to(device)
    model.load_state_dict(global_state)
    lr_t = round_lr(float(lr), server_round, num_rounds)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_t, weight_decay=1e-4)
    dice_loss = DiceLoss(sigmoid=True, batch=True)
    gen = torch.Generator(device=device).manual_seed(rs)

    model.train()
    total, n_steps = 0.0, 0
    for _ in range(int(local_epochs)):
        perm = torch.randperm(len(images), device=device, generator=gen)
        for s in range(0, len(perm), batch_size):
            b = perm[s:s + batch_size]
            if images.device != device:                          # data in host memory: take this batch with the same indices and move it to the GPU
                bi = b.to(images.device)
                xb, yb = images[bi].to(device), masks[bi].to(device)
            else:
                xb, yb = images[b], masks[b]
            x, y = augment(to_input(xb), yb.unsqueeze(1).float(), gen)
            with torch.autocast("cuda", dtype=AMP_DTYPE):
                logits = model(x)
                loss = dice_loss(logits, y) + F.binary_cross_entropy_with_logits(logits, y)
            check_finite(loss, where or f"hospital {site_index} round {server_round}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
            n_steps += 1
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return state, {"train_loss": total / n_steps, "n_steps": n_steps, "lr": lr_t, "round_seed": rs}
