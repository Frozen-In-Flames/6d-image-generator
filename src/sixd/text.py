"""Text conditioning: the working form of the article's Transformer stage.

The printed TextImageTransformer cannot run as written (undefined
IMAGE_VOCAB_SIZE, raw text and image tensors fed to a Transformer with
d_model 512, cross-entropy against the original image). This module
implements the stage's stated role instead: a small text encoder
(embedding plus a Transformer encoder at d_model 128, matching the
latent size) turns the prompt into a conditioning vector, and the
generator's features attend to the prompt's token embeddings through
cross-attention, so the words of the prompt steer the generated image.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .data import VOCAB_SIZE


class TextEncoder(nn.Module):
    """Embedding plus Transformer encoder, d_model 128 to match LATENT_SIZE."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 128,
                 nhead: int = 4, num_layers: int = 2, max_len: int = 16):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos_embedding, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256,
            batch_first=True, dropout=0.0,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, token_ids):
        # token_ids: (B, L). Returns token embeddings (B, L, d_model)
        # and a pooled conditioning vector (B, d_model).
        mask = token_ids == 0
        x = self.embedding(token_ids) * math.sqrt(self.d_model)
        x = x + self.pos_embedding[:, : token_ids.size(1), :]
        x = self.encoder(x, src_key_padding_mask=mask)
        x = self.norm(x)
        pooled = x.masked_fill(mask.unsqueeze(-1), 0.0).sum(dim=1)
        lengths = (~mask).sum(dim=1, keepdim=True).clamp(min=1)
        pooled = pooled / lengths
        return x, pooled


class CrossAttention(nn.Module):
    """Generator features attend to prompt token embeddings."""

    def __init__(self, channels: int, d_model: int = 128, nhead: int = 4):
        super().__init__()
        self.query = nn.Linear(channels, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.out = nn.Linear(d_model, channels)
        self.norm = nn.LayerNorm(channels)

    def forward(self, features, token_embeddings, pad_mask=None):
        # features: (B, C, H, W). token_embeddings: (B, L, d_model).
        b, c, h, w = features.shape
        flat = features.permute(0, 2, 3, 1).reshape(b, h * w, c)
        q = self.query(flat)
        k = self.key(token_embeddings)
        v = self.value(token_embeddings)
        attended, _ = self.attn(q, k, v, key_padding_mask=pad_mask)
        out = self.norm(flat + self.out(attended))
        return out.reshape(b, h, w, c).permute(0, 3, 1, 2)


class ImageEmbedder(nn.Module):
    """Small conv net that pools an RGB image to a 128-dim embedding.

    Used only for the text-image match score: cosine similarity between
    the prompt embedding and the pooled embedding of the generated RGB.
    """

    def __init__(self, d_model: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(128, d_model)

    def forward(self, rgb):
        x = self.net(rgb).flatten(1)
        x = self.proj(x)
        return nn.functional.normalize(x, dim=1)
