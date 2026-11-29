"""2D U-Net (MONAI implementation). Input: 3 channels (pre-contrast / FLAIR / post-contrast); output: 1 channel of logits.

The encoder halves the image four times (256 -> 128 -> 64 -> 32 -> 16) and extracts features, the decoder upsamples
back to 256x256 and scores every pixel, and skip connections pass the details of each resolution from the encoder to
the decoder. A logit > 0 means tumour (sigmoid probability > 0.5).
The model works on single 2D slices (small, fast and memory-efficient); for evaluation the slices of a patient are
stacked back into a 3D volume to compute the Dice.
"""
from monai.networks.nets import UNet   # MONAI: deep-learning library for medical imaging, with a U-Net implementation


def build_unet():
    return UNet(
        spatial_dims=2,                    # 2D images
        in_channels=3,                     # 3 input channels (three MRI sequences)
        out_channels=1,                    # 1 output channel (tumour or not, per pixel)
        channels=(32, 64, 128, 256, 512),  # number of feature maps per level, increasing with depth
        strides=(2, 2, 2, 2),              # each level halves height and width, 4 times in total
        num_res_units=2,                   # 2 residual units per level, which ease the training of deeper networks
        norm="batch",                      # batch normalisation for stable training
    )
