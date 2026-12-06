"""Unit tests for the 6D Image Generator (P3).

Shapes are checked at both the 64x64 demo config and the 256x256 full
config. The reparameterize round-trip checks that a sampled latent has
the requested mean and variance within tolerance.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sixd.data import SyntheticDataset, tokenize  # noqa: E402
from sixd.models import (  # noqa: E402
    Decoder,
    Discriminator,
    Encoder,
    Generator,
    reparameterize,
)
from sixd.text import ImageEmbedder, TextEncoder  # noqa: E402


def test_encoder_shapes_demo():
    enc = Encoder(128, 32, 64)
    x = torch.randn(2, 3, 64, 64)
    mean, log_var = enc(x)
    assert mean.shape == (2, 128), mean.shape
    assert log_var.shape == (2, 128), log_var.shape


def test_encoder_shapes_full():
    enc = Encoder(128, 32, 256)
    x = torch.randn(1, 3, 256, 256)
    mean, log_var = enc(x)
    assert mean.shape == (1, 128), mean.shape
    assert log_var.shape == (1, 128), log_var.shape


def test_decoder_shapes_demo():
    dec = Decoder(128, 32, 64)
    z = torch.randn(2, 128)
    out = dec(z)
    assert out.shape == (2, 3, 64, 64), out.shape
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_decoder_shapes_full():
    dec = Decoder(128, 32, 256)
    z = torch.randn(1, 128)
    out = dec(z)
    assert out.shape == (1, 3, 256, 256), out.shape


def test_generator_six_channels_demo():
    gen = Generator(128, 128, 32, 64)
    z = torch.randn(2, 128)
    cond = torch.randn(2, 128)
    out = gen(z, cond)
    assert out.shape == (2, 6, 64, 64), out.shape
    assert out[:, :3].min() >= -1.0 and out[:, :3].max() <= 1.0
    assert out[:, 3].min() >= 0.0 and out[:, 3].max() <= 1.0
    assert out[:, 4:].min() >= -1.0 and out[:, 4:].max() <= 1.0


def test_generator_six_channels_full():
    gen = Generator(128, 128, 32, 256)
    z = torch.randn(1, 128)
    cond = torch.randn(1, 128)
    out = gen(z, cond)
    assert out.shape == (1, 6, 256, 256), out.shape


def test_generator_cross_attention_changes_output():
    torch.manual_seed(0)
    gen = Generator(128, 128, 32, 64)
    gen.eval()
    z = torch.randn(1, 128)
    cond = torch.randn(1, 128)
    enc = TextEncoder()
    tok_a = torch.tensor([tokenize("a pharaoh in the style of Egyptian hieroglyphics")])
    tok_b = torch.tensor([tokenize("a red circle on a blue field")])
    emb_a, _ = enc(tok_a)
    emb_b, _ = enc(tok_b)
    with torch.no_grad():
        out_a = gen(z, cond, emb_a, tok_a == 0)
        out_b = gen(z, cond, emb_b, tok_b == 0)
    assert not torch.allclose(out_a, out_b)


def test_discriminator_shape():
    disc = Discriminator(32, 64)
    x = torch.randn(2, 3, 64, 64)
    out = disc(x)
    assert out.shape == (2, 1), out.shape
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_reparameterize_round_trip():
    torch.manual_seed(0)
    mean = torch.zeros(4096, 128)
    log_var = torch.zeros(4096, 128)
    z = reparameterize(mean, log_var)
    assert z.shape == (4096, 128)
    assert abs(z.mean().item()) < 0.05, z.mean().item()
    assert abs(z.std().item() - 1.0) < 0.05, z.std().item()


def test_text_encoder_shapes():
    enc = TextEncoder()
    tok = torch.tensor([tokenize("a pharaoh in the style of Egyptian hieroglyphics")])
    emb, pooled = enc(tok)
    assert emb.shape == (1, 16, 128), emb.shape
    assert pooled.shape == (1, 128), pooled.shape


def test_image_embedder_shape():
    emb = ImageEmbedder()
    x = torch.rand(2, 3, 64, 64)
    out = emb(x)
    assert out.shape == (2, 128), out.shape
    assert torch.allclose(out.norm(dim=1), torch.ones(2), atol=1e-5)


def test_dataset_ground_truth_shapes():
    ds = SyntheticDataset(size=64, count=16, seed=42)
    rgb, depth, flow, caption = ds[0]
    assert rgb.shape == (3, 64, 64)
    assert depth.shape == (1, 64, 64)
    assert flow.shape == (2, 64, 64)
    assert depth.min() >= 0.0 and depth.max() <= 1.0
    assert caption in ds._scenes[0].caption
    scene = ds.ground_truth_for_caption("a pharaoh in the style of Egyptian hieroglyphics")
    assert scene.rgb.shape == (64, 64, 3)
    assert scene.flow.shape == (64, 64, 2)
