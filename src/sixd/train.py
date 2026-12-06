"""Training loop.

One combined backward pass per step over the summed losses. The
printed training loop used a sequence of retain_graph=True
backpropagations over a shared latent graph; this reimplementation
replaces that with explicit, separate loss terms summed into one
backward pass, and records the choice here and in the build report.

Losses per step:
- VAE: reconstruction MSE plus KL divergence (encoder/decoder).
- GAN: binary cross entropy generator and discriminator losses on the
  RGB channels, targets sized from the actual batch.
- Transformer stage: cosine-similarity text-image matching loss between
  the prompt embedding and the pooled embedding of the generated RGB,
  trained with a shuffled-caption contrast term.
- Depth: MSE of the generator depth head against synthetic ground truth.
- Flow: MSE of the generator flow head against synthetic ground truth.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from .config import Config, describe
from .data import SyntheticDataset, tokenize
from .models import build_models, build_optimizers, reparameterize, vae_loss


def train(config: Config, out_dir: str, log_path: str | None = None):
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = config.resolve_device()
    torch.set_num_threads(2)
    models = build_models(config, device)
    optimizers = build_optimizers(models, config.lr, config.beta1, config.beta2)
    dataset = SyntheticDataset(size=config.image_size, count=config.dataset_size,
                               seed=config.seed)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers,
        collate_fn=_collate,
    )
    bce = nn.BCELoss()
    history = []
    started = time.time()
    for epoch in range(config.epochs):
        totals = {"vae": 0.0, "gan_g": 0.0, "gan_d": 0.0, "match": 0.0,
                  "rgb": 0.0, "depth": 0.0, "flow": 0.0, "steps": 0}
        for rgb, depth, flow, captions in loader:
            rgb = rgb.to(device)
            depth = depth.to(device)
            flow = flow.to(device)
            tokens = torch.tensor([tokenize(c) for c in captions], device=device)
            batch = rgb.size(0)
            mean, log_var = models["encoder"](rgb)
            z = reparameterize(mean, log_var)
            recon = models["decoder"](z)
            # KL warmup over the first 3 epochs: the KL term starts at 0
            # so the encoder first learns to carry signal, then the
            # prior pressure ramps in. Without warmup the encoder
            # collapsed to a zero posterior in the first demo runs.
            kl_warmup = min(1.0, (epoch + 1) / 3.0)
            vae, _, _ = vae_loss(recon, rgb, mean, log_var,
                                config.kl_weight * kl_warmup)

            token_emb, cond = models["text_encoder"](tokens)
            pad_mask = tokens == 0
            gen = models["generator"](z, cond, token_emb, pad_mask)
            gen_rgb = (gen[:, :3] + 1.0) / 2.0
            gen_depth = gen[:, 3:4]
            gen_flow = gen[:, 4:6]

            real_out = models["discriminator"](rgb)
            fake_out = models["discriminator"](gen_rgb.detach())
            ones = torch.ones_like(real_out)
            zeros = torch.zeros_like(fake_out)
            gan_d = bce(real_out, ones) + bce(fake_out, zeros)
            fake_out_g = models["discriminator"](gen_rgb)
            gan_g = bce(fake_out_g, torch.ones_like(fake_out_g))

            img_emb = models["image_embedder"](gen_rgb)
            text_emb = nn.functional.normalize(cond, dim=1)

            def info_nce(text_e, img_e, temperature: float = 0.07):
                sim = (text_e @ img_e.T) / temperature
                labels = torch.arange(sim.size(0), device=sim.device)
                return 0.5 * (
                    nn.functional.cross_entropy(sim, labels)
                    + nn.functional.cross_entropy(sim.T, labels)
                )

            # InfoNCE over the batch: the model must pick the right
            # caption among all in-batch captions. The earlier hinge
            # form (1 - pos + neg) was satisfied by a single binary
            # feature, warm versus cool backgrounds, so the match score
            # could not tell captions apart. InfoNCE forces finer
            # features and is the honest form of the matching loss.
            match_loss = info_nce(text_emb, img_emb)

            # Real-pair contrastive term: the same embedder must match
            # real synthetic images to their own captions and not to
            # other captions. Without this term the match loss has no
            # stable anchor, because both the text embedding and the
            # generated-image embedding move at once; the score stayed
            # at chance in the first demo run. This term trains the
            # embedder on ground-truth pairs inside the same loop.
            img_emb_real = models["image_embedder"](rgb)
            match_loss = match_loss + info_nce(text_emb, img_emb_real)

            # Generator RGB supervision: given a latent sampled from the
            # encoder posterior of an image with caption c, the generator
            # must reproduce that image's RGB. The printed design gives
            # the generator no direct RGB supervision (adversarial loss
            # only), so its RGB output had no anchor to the caption's
            # scene. This term is the conditional-generation anchor;
            # at generation time the latent is sampled, not encoded.
            rgb_loss = nn.functional.mse_loss(gen_rgb, rgb)

            depth_loss = nn.functional.mse_loss(gen_depth, depth)
            flow_loss = nn.functional.mse_loss(gen_flow, flow / 2.0)

            total = (vae + gan_g + gan_d
                     + config.match_weight * match_loss
                     + rgb_loss
                     + config.depth_weight * depth_loss
                     + config.flow_weight * flow_loss)
            for opt in optimizers.values():
                opt.zero_grad()
            total.backward()
            for opt in optimizers.values():
                opt.step()

            totals["vae"] += vae.item()
            totals["gan_g"] += gan_g.item()
            totals["gan_d"] += gan_d.item()
            totals["match"] += match_loss.item()
            totals["rgb"] += rgb_loss.item()
            totals["depth"] += depth_loss.item()
            totals["flow"] += flow_loss.item()
            totals["steps"] += 1
        row = {k: (v / totals["steps"] if k != "steps" else v) for k, v in totals.items()}
        row["epoch"] = epoch + 1
        history.append(row)
        print(f"Epoch {epoch + 1}, VAE Loss: {row['vae']:.4f}, "
              f"GAN Generator Loss: {row['gan_g']:.4f}, "
              f"GAN Discriminator Loss: {row['gan_d']:.4f}, "
              f"Match Loss: {row['match']:.4f}, "
              f"RGB Loss: {row['rgb']:.4f}, "
              f"Depth Loss: {row['depth']:.4f}, Flow Loss: {row['flow']:.4f}",
              flush=True)
    os.makedirs(out_dir, exist_ok=True)
    names = {"encoder": "encoder.pth", "decoder": "decoder.pth",
             "generator": "generator.pth", "discriminator": "discriminator.pth"}
    for key, fname in names.items():
        torch.save(models[key].state_dict(), os.path.join(out_dir, fname))
    torch.save(models["text_encoder"].state_dict(),
               os.path.join(out_dir, "transformer.pth"))
    torch.save(models["image_embedder"].state_dict(),
               os.path.join(out_dir, "image_embedder.pth"))
    run_log = {
        "config": describe(config),
        "device": device,
        "seconds": round(time.time() - started, 1),
        "history": history,
        "checkpoints": sorted(names.values()) + ["transformer.pth", "image_embedder.pth"],
        "gradient_handling": "one combined backward pass per step over summed losses",
        "data": "seeded synthetic procedural dataset, no ImageNet download",
    }
    if log_path is None:
        log_path = os.path.join(out_dir, "train_log.json")
    with open(log_path, "w", encoding="utf-8") as fh:
        json.dump(run_log, fh, indent=2)
    return run_log


def _collate(batch):
    rgb = torch.stack([torch.as_tensor(b[0], dtype=torch.float32) for b in batch])
    depth = torch.stack([torch.as_tensor(b[1], dtype=torch.float32) for b in batch])
    flow = torch.stack([torch.as_tensor(b[2], dtype=torch.float32) for b in batch])
    captions = [b[3] for b in batch]
    return rgb, depth, flow, captions
