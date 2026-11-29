"""The federated server checks "received local model = update hash in the training log" (fl/strategies.update_matches_log).

  1 honest: the client writes the log and sends the update from the same state -> match (the ArrayRecord round trip does
    not change the hash)
  2 update given to the server does not match the log (A submitted, hash of B logged) -> rejected
  3 no log submitted with the update -> rejected
Run: python -m pytest tests/test_update_log.py -v
"""
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import paths  # noqa: E402,F401
from flwr.app import ArrayRecord, ConfigRecord, RecordDict  # noqa: E402
from local_train import state_hash  # noqa: E402
from model import build_unet  # noqa: E402
import strategies as S  # noqa: E402


def _state(seed):
    torch.manual_seed(seed)
    return {k: v.clone() for k, v in build_unet().state_dict().items()}


def _reply(sent, logged):
    return RecordDict({"arrays": ArrayRecord(sent), "log": ConfigRecord({"update-hash": state_hash(logged)})})


def test_honest_matches():
    st = _state(0)
    assert S.update_matches_log(_reply(st, st))


def test_swapped_update_rejected():
    honest, cheat = _state(0), _state(0)
    k = next(k for k, v in cheat.items() if v.is_floating_point())
    cheat[k].view(-1)[0] += 1e-3                     # one parameter changed
    assert not S.update_matches_log(_reply(cheat, honest))


def test_missing_log_rejected():
    assert not S.update_matches_log(RecordDict({"arrays": ArrayRecord(_state(0))}))
