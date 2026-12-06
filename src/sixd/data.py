"""Seeded synthetic procedural dataset with exact depth and flow ground truth.

No ImageNet download exists anywhere in the v1 code path. The default
dataset is generated in memory by this module: shapes, gradients, and
textures with captions from a fixed caption set, rendered at the
configured size with exact ground-truth depth (from the procedural
geometry) and exact ground-truth flow (from the procedural motion
parameters). A user-supplied local folder of images plus a captions
file is supported as an option; see load_local_folder.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image

# Fixed caption set. Each caption names one scene template. The article's
# example prompt is the first caption, so the demo run uses it verbatim.
CAPTIONS = [
    "a pharaoh in the style of Egyptian hieroglyphics",
    "a red circle on a blue field",
    "a green triangle over a yellow sun",
    "a blue square in a desert dusk",
    "a golden pyramid under a red sun",
    "a white crescent moon over teal water",
    "a purple mountain range at dawn",
    "an orange ring around a black star",
]

# Word vocabulary for the text encoder: every word that appears in the
# fixed caption set, plus padding and unknown tokens.
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def build_vocab(captions=CAPTIONS) -> dict:
    words = [PAD_TOKEN, UNK_TOKEN]
    for caption in captions:
        for word in caption.lower().split():
            if word not in words:
                words.append(word)
    return {word: i for i, word in enumerate(words)}


VOCAB = build_vocab()
VOCAB_SIZE = len(VOCAB)


def tokenize(caption: str, max_len: int = 16) -> list:
    ids = [VOCAB.get(w, VOCAB[UNK_TOKEN]) for w in caption.lower().split()]
    ids = ids[:max_len]
    ids = ids + [VOCAB[PAD_TOKEN]] * (max_len - len(ids))
    return ids


@dataclass
class Scene:
    rgb: np.ndarray  # (H, W, 3) float32 in [0, 1]
    depth: np.ndarray  # (H, W) float32 in [0, 1], 1 is nearest
    flow: np.ndarray  # (H, W, 2) float32, pixels per frame, (u, v)
    caption: str


def _disk_mask(h, w, cy, cx, r):
    yy, xx = np.mgrid[0:h, 0:w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def _triangle_mask(h, w, apex_y, apex_x, base_y, half_base):
    yy, xx = np.mgrid[0:h, 0:w]
    t = np.clip((yy - apex_y) / max(base_y - apex_y, 1), 0.0, 1.0)
    half = half_base * t
    return (yy >= apex_y) & (yy <= base_y) & (np.abs(xx - apex_x) <= half)


def _rect_mask(h, w, y0, y1, x0, x1):
    yy, xx = np.mgrid[0:h, 0:w]
    return (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)


def _ring_mask(h, w, cy, cx, r_outer, r_inner):
    return _disk_mask(h, w, cy, cx, r_outer) & ~_disk_mask(h, w, cy, cx, r_inner)


def _gradient_background(h, w, top, bottom):
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    top = np.asarray(top, dtype=np.float32)
    bottom = np.asarray(bottom, dtype=np.float32)
    return top[None, None, :] * (1.0 - t) + bottom[None, None, :] * t


def render_scene(template: int, size: int, rng: np.random.Generator) -> Scene:
    """Render one procedural scene. template selects the caption/scene type."""
    h = w = size
    caption = CAPTIONS[template % len(CAPTIONS)]
    depth = np.full((h, w), 0.15, dtype=np.float32)
    flow = np.zeros((h, w, 2), dtype=np.float32)
    jitter = lambda lo, hi: float(rng.uniform(lo, hi))

    if template % len(CAPTIONS) == 0:
        # Pharaoh scene: sandy gradient, golden pyramid, sun disc, rows of
        # hieroglyph-like bars. This is the procedural rendering of the
        # article's example prompt.
        rgb = _gradient_background(h, w, (0.98, 0.85, 0.55), (0.72, 0.52, 0.25))
        rgb = np.broadcast_to(rgb, (h, w, 3)).copy()
        sun = _disk_mask(h, w, size * 0.22, size * 0.72, size * 0.11)
        rgb[sun] = (0.95, 0.75, 0.15)
        depth[sun] = 0.35
        flow[sun] = (0.0, 0.0)
        tri = _triangle_mask(h, w, size * 0.30, size * 0.50, size * 0.82, size * 0.34)
        rgb[tri] = (0.85, 0.65, 0.12)
        depth[tri] = 0.85
        flow[tri] = (jitter(-1.5, 1.5), 0.0)
        for row in range(3):
            y0 = int(size * (0.86 + row * 0.04))
            for k in range(6):
                x0 = int(size * (0.10 + k * 0.14))
                bar = _rect_mask(h, w, y0, y0 + max(2, size // 32), x0, x0 + max(3, size // 16))
                rgb[bar] = (0.25, 0.15, 0.05)
                depth[bar] = 0.55
    elif template % len(CAPTIONS) == 1:
        rgb = np.broadcast_to(
            _gradient_background(h, w, (0.10, 0.20, 0.75), (0.05, 0.10, 0.45)), (h, w, 3)
        ).copy()
        disk = _disk_mask(h, w, size * 0.5 + jitter(-4, 4), size * 0.5 + jitter(-4, 4), size * 0.22)
        rgb[disk] = (0.85, 0.10, 0.10)
        depth[disk] = 0.9
        flow[disk] = (jitter(-2.0, 2.0), jitter(-1.0, 1.0))
    elif template % len(CAPTIONS) == 2:
        rgb = np.broadcast_to(
            _gradient_background(h, w, (0.95, 0.85, 0.30), (0.85, 0.60, 0.10)), (h, w, 3)
        ).copy()
        sun = _disk_mask(h, w, size * 0.30, size * 0.70, size * 0.13)
        rgb[sun] = (0.98, 0.85, 0.15)
        depth[sun] = 0.4
        tri = _triangle_mask(h, w, size * 0.35, size * 0.45, size * 0.85, size * 0.30)
        rgb[tri] = (0.10, 0.55, 0.20)
        depth[tri] = 0.8
        flow[tri] = (jitter(-1.0, 1.0), 0.0)
    elif template % len(CAPTIONS) == 3:
        rgb = np.broadcast_to(
            _gradient_background(h, w, (0.95, 0.60, 0.35), (0.45, 0.20, 0.35)), (h, w, 3)
        ).copy()
        sq = _rect_mask(h, w, int(size * 0.30), int(size * 0.70), int(size * 0.35), int(size * 0.65))
        rgb[sq] = (0.10, 0.25, 0.80)
        depth[sq] = 0.85
        flow[sq] = (0.0, jitter(-2.0, 2.0))
    elif template % len(CAPTIONS) == 4:
        rgb = np.broadcast_to(
            _gradient_background(h, w, (0.55, 0.75, 0.95), (0.95, 0.80, 0.55)), (h, w, 3)
        ).copy()
        sun = _disk_mask(h, w, size * 0.20, size * 0.75, size * 0.10)
        rgb[sun] = (0.90, 0.15, 0.10)
        depth[sun] = 0.35
        tri = _triangle_mask(h, w, size * 0.28, size * 0.50, size * 0.85, size * 0.36)
        rgb[tri] = (0.85, 0.68, 0.20)
        depth[tri] = 0.9
        flow[tri] = (jitter(-1.5, 1.5), 0.0)
    elif template % len(CAPTIONS) == 5:
        rgb = np.broadcast_to(
            _gradient_background(h, w, (0.05, 0.15, 0.35), (0.05, 0.45, 0.50)), (h, w, 3)
        ).copy()
        disk = _disk_mask(h, w, size * 0.35, size * 0.60, size * 0.14)
        ring = _ring_mask(h, w, size * 0.35, size * 0.60, size * 0.14, size * 0.09)
        rgb[ring] = (0.95, 0.95, 0.90)
        depth[ring] = 0.8
        flow[ring] = (jitter(-1.0, 1.0), 0.0)
    elif template % len(CAPTIONS) == 6:
        rgb = np.broadcast_to(
            _gradient_background(h, w, (0.95, 0.70, 0.45), (0.35, 0.25, 0.55)), (h, w, 3)
        ).copy()
        tri1 = _triangle_mask(h, w, size * 0.30, size * 0.30, size * 0.80, size * 0.28)
        tri2 = _triangle_mask(h, w, size * 0.45, size * 0.68, size * 0.80, size * 0.24)
        rgb[tri1] = (0.35, 0.20, 0.55)
        rgb[tri2] = (0.25, 0.15, 0.45)
        depth[tri1] = 0.7
        depth[tri2] = 0.85
        flow[tri1] = (jitter(-1.0, 1.0), 0.0)
        flow[tri2] = (jitter(-1.0, 1.0), 0.0)
    else:
        rgb = np.broadcast_to(
            _gradient_background(h, w, (0.05, 0.05, 0.10), (0.15, 0.10, 0.25)), (h, w, 3)
        ).copy()
        ring = _ring_mask(h, w, size * 0.5, size * 0.5, size * 0.22, size * 0.15)
        rgb[ring] = (0.95, 0.45, 0.10)
        depth[ring] = 0.8
        flow[ring] = (0.0, jitter(-2.0, 2.0))
        star = _disk_mask(h, w, size * 0.5, size * 0.5, size * 0.06)
        rgb[star] = (0.05, 0.05, 0.05)
        depth[star] = 0.95
    return Scene(rgb=np.clip(rgb, 0.0, 1.0).astype(np.float32), depth=depth,
                 flow=flow.astype(np.float32), caption=caption)


class SyntheticDataset:
    """In-memory seeded synthetic dataset.

    Each item is (rgb, depth, flow, caption) where rgb is a (3, H, W)
    float tensor in [0, 1], depth is (1, H, W) in [0, 1], flow is
    (2, H, W) in pixels per frame, and caption is a string.
    """

    def __init__(self, size: int = 64, count: int = 256, seed: int = 42):
        self.size = size
        self.count = count
        self.seed = seed
        self._scenes = []
        rng = np.random.default_rng(seed)
        for i in range(count):
            template = i % len(CAPTIONS)
            scene_rng = np.random.default_rng(seed * 1000003 + i)
            self._scenes.append(render_scene(template, size, scene_rng))

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        scene = self._scenes[index]
        rgb = np.transpose(scene.rgb, (2, 0, 1))
        depth = scene.depth[None, :, :]
        flow = np.transpose(scene.flow, (2, 0, 1))
        return rgb, depth, flow, scene.caption

    def ground_truth_for_caption(self, caption: str):
        """Return the first scene whose caption matches, for metric checks."""
        for scene in self._scenes:
            if scene.caption == caption:
                return scene
        raise KeyError(f"no scene for caption: {caption}")


def load_local_folder(folder: str, captions_path: str, size: int = 256):
    """Optional user-supplied local dataset.

    folder holds image files; captions_path is a JSON file mapping file
    name to caption. Depth and flow ground truth are not available for
    real photos, so depth/flow supervision is skipped for these items
    (the training loop treats them as RGB-only samples).
    """
    with open(captions_path, "r", encoding="utf-8") as fh:
        captions = json.load(fh)
    items = []
    for name, caption in sorted(captions.items()):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        img = Image.open(path).convert("RGB").resize((size, size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        items.append((np.transpose(arr, (2, 0, 1)), caption))
    return items
