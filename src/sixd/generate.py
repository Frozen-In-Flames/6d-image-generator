"""Generation: sample a latent conditioned on a prompt, save six channels.

Generation samples a latent vector conditioned on the prompt, with no
dataset image at generation time. The printed generate_image pulled a
real image from the dataloader and encoded it, so the output derived
from a dataset image, not from the prompt alone; that is fixed here.

Flow channels are stored in pixels per frame. The generator's flow
head outputs tanh in [-1, 1], which represents flow divided by 2 (the
procedural ground truth spans about -2 to 2 pixels per frame), so the
saved flow is the head output times 2.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
from PIL import Image

from .config import Config
from .data import SyntheticDataset, tokenize
from .metrics import depth_mae, flow_endpoint_error, match_score
from .models import build_models

FLOW_SCALE = 2.0


def _load_models(config: Config, checkpoint_dir: str, device: str):
    models = build_models(config, device)
    models["encoder"].load_state_dict(
        torch.load(os.path.join(checkpoint_dir, "encoder.pth"), map_location=device, weights_only=True))
    models["decoder"].load_state_dict(
        torch.load(os.path.join(checkpoint_dir, "decoder.pth"), map_location=device, weights_only=True))
    models["generator"].load_state_dict(
        torch.load(os.path.join(checkpoint_dir, "generator.pth"), map_location=device, weights_only=True))
    models["discriminator"].load_state_dict(
        torch.load(os.path.join(checkpoint_dir, "discriminator.pth"), map_location=device, weights_only=True))
    models["text_encoder"].load_state_dict(
        torch.load(os.path.join(checkpoint_dir, "transformer.pth"), map_location=device, weights_only=True))
    models["image_embedder"].load_state_dict(
        torch.load(os.path.join(checkpoint_dir, "image_embedder.pth"), map_location=device, weights_only=True))
    for model in models.values():
        model.eval()
    return models


def generate_sixd(models, prompt: str, seed: int, device: str, config: Config):
    torch.manual_seed(seed)
    with torch.no_grad():
        tokens = torch.tensor([tokenize(prompt)], device=device)
        token_emb, cond = models["text_encoder"](tokens)
        pad_mask = tokens == 0
        z = torch.randn(1, config.latent_size, device=device)
        gen = models["generator"](z, cond, token_emb, pad_mask)
        rgb = ((gen[0, :3] + 1.0) / 2.0).clamp(0, 1).cpu().numpy()
        depth = gen[0, 3].clamp(0, 1).cpu().numpy()
        flow = (gen[0, 4:6] * FLOW_SCALE).cpu().numpy()
        img_emb = models["image_embedder"](
            torch.as_tensor(rgb[None], dtype=torch.float32, device=device))
        text_emb = torch.nn.functional.normalize(cond, dim=1)
        score = match_score(text_emb[0].cpu(), img_emb[0].cpu())
    sixd = np.concatenate(
        [rgb, depth[None], flow], axis=0).astype(np.float32)
    return sixd, score


def save_outputs(sixd: np.ndarray, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rgb = sixd[:3]
    depth = sixd[3]
    flow = sixd[4:6]
    rgb_img = Image.fromarray(
        (np.transpose(rgb, (1, 2, 0)) * 255).round().astype(np.uint8))
    depth_img = Image.fromarray((depth * 255).round().astype(np.uint8), mode="L")
    flow_rgb = np.zeros((flow.shape[1], flow.shape[2], 3), dtype=np.uint8)
    flow_rgb[:, :, 0] = np.clip((flow[0] / FLOW_SCALE * 0.5 + 0.5) * 255, 0, 255)
    flow_rgb[:, :, 1] = np.clip((flow[1] / FLOW_SCALE * 0.5 + 0.5) * 255, 0, 255)
    flow_rgb[:, :, 2] = 128
    flow_img = Image.fromarray(flow_rgb)
    paths = {
        "npz": os.path.join(out_dir, "sixd.npz"),
        "rgb": os.path.join(out_dir, "rgb.png"),
        "depth": os.path.join(out_dir, "depth.png"),
        "flow": os.path.join(out_dir, "flow.png"),
    }
    np.savez(paths["npz"], sixd=sixd,
             channels=["R", "G", "B", "depth", "flow_u", "flow_v"])
    rgb_img.save(paths["rgb"])
    depth_img.save(paths["depth"])
    flow_img.save(paths["flow"])
    return paths


def generate(config: Config, checkpoint_dir: str, prompt: str, seed: int,
             out_dir: str, log_path: str | None = None):
    torch.set_num_threads(2)
    device = config.resolve_device()
    models = _load_models(config, checkpoint_dir, device)
    started = time.time()
    sixd, score = generate_sixd(models, prompt, seed, device, config)
    gen_seconds = time.time() - started
    paths = save_outputs(sixd, out_dir)

    # Metrics against the synthetic ground truth of the same caption.
    dataset = SyntheticDataset(size=config.image_size, count=config.dataset_size,
                               seed=config.seed)
    scene = dataset.ground_truth_for_caption(prompt)
    mae = depth_mae(sixd[3], scene.depth)
    epe = flow_endpoint_error(np.transpose(sixd[4:6], (1, 2, 0)), scene.flow)
    baseline_mae = depth_mae(np.full_like(scene.depth, scene.depth.mean()), scene.depth)
    baseline_epe = flow_endpoint_error(np.zeros_like(scene.flow), scene.flow)
    # Flow on moving pixels only: the procedural ground truth is zero
    # on about 90 percent of pixels, so a zero predictor wins the global
    # average easily. The fair check for whether the flow channels carry
    # motion signal is the error where motion exists.
    gt_flow = scene.flow
    moving = np.sqrt(np.sum(gt_flow ** 2, axis=-1)) > 0.1
    pred_flow = np.transpose(sixd[4:6], (1, 2, 0))
    if moving.any():
        epe_moving = float(np.mean(np.sqrt(
            np.sum((pred_flow[moving] - gt_flow[moving]) ** 2, axis=-1))))
        baseline_epe_moving = float(np.mean(np.sqrt(
            np.sum(gt_flow[moving] ** 2, axis=-1))))
        moving_fraction = round(float(moving.mean()), 4)
    else:
        epe_moving = 0.0
        baseline_epe_moving = 0.0
        moving_fraction = 0.0

    # Chance-level match: same generated image scored against other
    # captions from the fixed set. A word-shuffled copy of the same
    # caption is not a control: the pooled text embedding is nearly
    # unchanged by word order, so it scores identically. The real
    # control is a different caption, which must score lower.
    from .data import CAPTIONS

    rng = np.random.default_rng(seed)
    others = [c for c in CAPTIONS if c != prompt]
    shuffled_scores = []
    with torch.no_grad():
        tokens = torch.tensor([tokenize(prompt)], device=device)
        _, cond = models["text_encoder"](tokens)
        text_emb = torch.nn.functional.normalize(cond, dim=1)[0].cpu()
        img = torch.as_tensor(sixd[:3][None], dtype=torch.float32, device=device)
        img_emb = models["image_embedder"](img)[0].cpu()
        for _ in range(8):
            shuffled = str(rng.choice(others))
            tok = torch.tensor([tokenize(shuffled)], device=device)
            _, cond_s = models["text_encoder"](tok)
            shuffled_scores.append(match_score(
                torch.nn.functional.normalize(cond_s, dim=1)[0].cpu(), img_emb))
    run_log = {
        "prompt": prompt,
        "seed": seed,
        "config": {"image_size": config.image_size, "latent_size": config.latent_size},
        "generation_seconds": round(gen_seconds, 3),
        "text_image_match_score": round(score, 4),
        "shuffled_caption_match_mean": round(float(np.mean(shuffled_scores)), 4),
        "shuffled_caption_match_scores": [round(s, 4) for s in shuffled_scores],
        "depth_mae": round(mae, 4),
        "depth_mae_mean_depth_baseline": round(baseline_mae, 4),
        "flow_endpoint_error": round(epe, 4),
        "flow_endpoint_error_zero_flow_baseline": round(baseline_epe, 4),
        "flow_endpoint_error_moving_pixels": round(epe_moving, 4),
        "flow_endpoint_error_moving_pixels_zero_flow_baseline": round(baseline_epe_moving, 4),
        "moving_pixel_fraction": moving_fraction,
        "channels": ["R", "G", "B", "depth", "flow_u", "flow_v"],
        "shape": list(sixd.shape),
        "paths": paths,
    }
    if log_path is None:
        log_path = os.path.join(out_dir, "generate_log.json")
    with open(log_path, "w", encoding="utf-8") as fh:
        json.dump(run_log, fh, indent=2)
    return run_log
