"""Models: clean reimplementation of the article's three-stage design.

Corrections applied here (recorded in docs/BUILD_REPORT.md as corrected
copy defects, never as the author's errors):

- Encoder: the printed reshape x.view(-1, LATENT_SIZE*2) cannot produce
  one (mean, logvar) pair per sample from a (LATENT_SIZE*2, 8, 8) feature
  map. Replaced by an explicit flatten plus a linear projection to a
  128-dim mean vector and a 128-dim log-variance vector.
- Decoder: the printed reshape x.view(-1, LATENT_SIZE, 8, 8) needs 8192
  numbers per sample from a 128-dim latent. Replaced by a linear
  projection from the 128-dim latent to a feature map, then transposed
  convolutions with ReLU and a sigmoid final output.
- Generator: the printed first transposed convolution expects a 4D input
  shaped (LATENT_SIZE, 1, 1) but receives a flat 128-dim vector with no
  reshape printed. The reimplementation reshapes explicitly, and the
  output is six channels (RGB tanh, depth sigmoid, flow tanh), because
  the printed generator outputs 3 channels only and no depth or motion
  channel exists anywhere in the printed code.
- Transformer stage: cosine-similarity text-image matching loss between
  the prompt embedding and the pooled embedding of the generated RGB,
  trained jointly with the adversarial loss. The printed cross-entropy-against-the-
  original-image loss is recorded as a corrected defect, not
  carried forward. The matching loss is InfoNCE over the batch, so the
  model must pick the right caption among all in-batch captions; the
  earlier hinge form was satisfied by a single binary feature and could
  not tell captions apart. A real-pair InfoNCE term on ground-truth
  image-caption pairs anchors the embedder inside the same loop.
- Generator RGB supervision: mean squared error between the generated
  RGB and the input image, given a latent sampled from the encoder
  posterior of that image. The printed design gives the generator no
  direct RGB supervision (adversarial loss only), so its RGB output had
  no anchor to the caption's scene. At generation time the latent is
  sampled, not encoded.
- KL warmup: the KL weight ramps from 0 to full over the first 3 epochs
  so the encoder first learns to carry signal; without it the encoder
  collapsed to a zero posterior in the first demo runs.
- VAE reconstruction loss: mean squared error against images scaled to
  0 to 1, consistent with the sigmoid decoder output. The printed
  binary cross entropy against images normalized to -1 to 1 is
  inconsistent with the printed normalization and is not carried forward.
- Normalization: batch normalization after each encoder convolution and
  each decoder transposed convolution except the last. The printed VAE
  has none, and the plain conv plus ReLU stack loses signal layer by
  layer (measured feature std fell from 0.31 to 0.0035, the encoder
  collapsed to a zero posterior, KL 0, and the decoder ignored the
  latent). Batch normalization is the fix that makes the stated design
  trainable; the GAN stacks already used it as printed.
- Training gradient handling: one combined backward pass per step over
  the summed losses, instead of the printed sequence of
  retain_graph=True backpropagations over a shared latent graph.
- GAN adversarial targets are sized from the actual batch, not from a
  fixed BATCH_SIZE constant.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .text import CrossAttention, ImageEmbedder, TextEncoder


def _down_stages(image_size: int) -> int:
    """Number of stride-2 downsampling stages to reach a 4x4 feature map."""
    return int(math.log2(image_size)) - 2


class Encoder(nn.Module):
    """Convolutional encoder with ReLU activations, as stated in the article."""

    def __init__(self, latent_size: int = 128, base_channels: int = 32,
                 image_size: int = 64):
        super().__init__()
        self.latent_size = latent_size
        stages = _down_stages(image_size)
        channels = [3]
        for i in range(stages):
            channels.append(base_channels * (2 ** min(i, 3)))
        layers = []
        for i in range(stages):
            layers.append(nn.Conv2d(channels[i], channels[i + 1], 4, 2, 1))
            # Batch normalization keeps the feature scale alive through
            # the stack. Without it the printed design's plain conv plus
            # ReLU stack loses signal layer by layer (measured: feature
            # std fell from 0.31 to 0.0035 across the stack, the encoder
            # collapsed to a zero mean and log-variance, KL 0, and the
            # decoder ignored the latent). This is a training fix to the
            # stated design, recorded in the build report.
            layers.append(nn.BatchNorm2d(channels[i + 1]))
            layers.append(nn.ReLU())
        self.conv = nn.Sequential(*layers)
        self.flatten_dim = channels[-1] * 4 * 4
        self.fc_mean = nn.Linear(self.flatten_dim, latent_size)
        self.fc_logvar = nn.Linear(self.flatten_dim, latent_size)

    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(1)
        return self.fc_mean(x), self.fc_logvar(x)


class Decoder(nn.Module):
    """Transposed-conv decoder with ReLU and a sigmoid final output."""

    def __init__(self, latent_size: int = 128, base_channels: int = 32,
                 image_size: int = 64):
        super().__init__()
        stages = _down_stages(image_size)
        self.fc = nn.Linear(latent_size, base_channels * 8 * 4 * 4)
        channels = [base_channels * 8]
        for i in range(stages):
            channels.append(base_channels * (2 ** max(0, 3 - i - 1)) if i < stages - 1 else 32)
        channels[-1] = 32
        layers = []
        for i in range(stages):
            out_ch = 3 if i == stages - 1 else channels[i + 1]
            layers.append(nn.ConvTranspose2d(channels[i], out_ch, 4, 2, 1))
            if i < stages - 1:
                # Batch normalization for the same reason as the encoder:
                # it keeps the feature scale alive through the stack.
                layers.append(nn.BatchNorm2d(out_ch))
                layers.append(nn.ReLU())
        self.deconv = nn.Sequential(*layers)
        self.sigmoid = nn.Sigmoid()

    def forward(self, z):
        x = self.fc(z).view(-1, self.deconv[0].in_channels, 4, 4)
        x = self.deconv(x)
        return self.sigmoid(x)


def reparameterize(mean, log_var):
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)
    return mean + eps * std


class Generator(nn.Module):
    """Transposed-conv generator with batch norm and LeakyReLU 0.2.

    Input is the concatenation of a sampled latent vector and the prompt
    conditioning vector. Output is six channels at the configured size:
    RGB (tanh), depth (sigmoid), flow u/v (tanh). Cross-attention to the
    prompt token embeddings is applied at the 16x16 feature level.
    """

    def __init__(self, latent_size: int = 128, cond_size: int = 128,
                 base_channels: int = 32, image_size: int = 64):
        super().__init__()
        self.latent_size = latent_size
        self.cond_size = cond_size
        self.image_size = image_size
        stages = _down_stages(image_size)
        self.fc = nn.Linear(latent_size + cond_size, base_channels * 8 * 4 * 4)
        channels = [base_channels * 8]
        for i in range(stages):
            channels.append(base_channels * (2 ** max(0, 3 - i - 1)) if i < stages - 1 else 32)
        channels[-1] = 32
        self.blocks = nn.ModuleList()
        for i in range(stages):
            out_ch = channels[i + 1]
            block = nn.Sequential(
                nn.ConvTranspose2d(channels[i], out_ch, 4, 2, 1),
                nn.BatchNorm2d(out_ch),
                nn.LeakyReLU(0.2),
            )
            self.blocks.append(block)
        # Cross-attention is applied after the block that reaches 16x16
        # (block index 1 at every configured size).
        self.attn_stage = 1
        self.cross_attn = CrossAttention(channels[self.attn_stage + 1])
        self.rgb_head = nn.Conv2d(32, 3, 3, 1, 1)
        self.depth_head = nn.Conv2d(32, 1, 3, 1, 1)
        self.flow_head = nn.Conv2d(32, 2, 3, 1, 1)
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()

    def forward(self, z, cond, token_embeddings=None, pad_mask=None):
        x = self.fc(torch.cat([z, cond], dim=1))
        x = x.view(-1, self.blocks[0][0].in_channels, 4, 4)
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == self.attn_stage and token_embeddings is not None:
                x = self.cross_attn(x, token_embeddings, pad_mask)
        rgb = self.tanh(self.rgb_head(x))
        depth = self.sigmoid(self.depth_head(x))
        flow = self.tanh(self.flow_head(x))
        return torch.cat([rgb, depth, flow], dim=1)


class Discriminator(nn.Module):
    """Conv discriminator with batch norm and LeakyReLU 0.2, sigmoid output.

    Judges the RGB channels only, as the depth and flow channels have
    supervised ground truth and need no adversarial term.
    """

    def __init__(self, base_channels: int = 32, image_size: int = 64):
        super().__init__()
        stages = _down_stages(image_size)
        channels = [3]
        for i in range(stages):
            channels.append(base_channels * (2 ** min(i, 3)))
        layers = []
        for i in range(stages):
            layers.append(nn.Conv2d(channels[i], channels[i + 1], 4, 2, 1))
            if i > 0:
                layers.append(nn.BatchNorm2d(channels[i + 1]))
            layers.append(nn.LeakyReLU(0.2))
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Linear(channels[-1] * 4 * 4, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(1)
        return self.sigmoid(self.fc(x))


def vae_loss(reconstructed, original, mean, log_var, kl_weight: float = 1.0):
    # Mean reductions. The printed loss used a sum reduction for the
    # reconstruction term, which makes the VAE term dominate a combined
    # loss by three orders of magnitude (about 4000 at 64x64 versus about
    # 1 for the other terms). Mean reductions keep the terms comparable
    # so the GAN, matching, depth, and flow terms can train at all.
    recon = nn.functional.mse_loss(reconstructed, original, reduction="mean")
    kl = -0.5 * torch.mean(torch.sum(1 + log_var - mean.pow(2) - log_var.exp(), dim=1))
    return recon + kl_weight * kl, recon, kl


def build_models(config, device):
    size = config.image_size
    base = config.base_channels
    latent = config.latent_size
    models = {
        "encoder": Encoder(latent, base, size).to(device),
        "decoder": Decoder(latent, base, size).to(device),
        "generator": Generator(latent, latent, base, size).to(device),
        "discriminator": Discriminator(base, size).to(device),
        "text_encoder": TextEncoder(d_model=latent).to(device),
        "image_embedder": ImageEmbedder(d_model=latent).to(device),
    }
    return models


def build_optimizers(models, lr: float, beta1: float, beta2: float = 0.999):
    # One Adam optimizer per model group, as in the article.
    return {
        "encoder": torch.optim.Adam(models["encoder"].parameters(), lr=lr, betas=(beta1, beta2)),
        "decoder": torch.optim.Adam(models["decoder"].parameters(), lr=lr, betas=(beta1, beta2)),
        "generator": torch.optim.Adam(models["generator"].parameters(), lr=lr, betas=(beta1, beta2)),
        "discriminator": torch.optim.Adam(models["discriminator"].parameters(), lr=lr, betas=(beta1, beta2)),
        "transformer": torch.optim.Adam(
            list(models["text_encoder"].parameters())
            + list(models["image_embedder"].parameters()),
            lr=lr, betas=(beta1, beta2),
        ),
    }
