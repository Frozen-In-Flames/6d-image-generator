"""CLI over the 6D Image Generator pipeline: train, generate, view-prep.

Every run writes a JSON run log recording the fixed seed, the config,
and the measured results.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sixd.config import DEMO_CONFIG, FULL_CONFIG, Config, describe  # noqa: E402
from sixd.data import CAPTIONS  # noqa: E402
from sixd.generate import generate, generate_sixd, save_outputs  # noqa: E402
from sixd.models import build_models  # noqa: E402
from sixd.train import train  # noqa: E402

EXAMPLE_PROMPT = CAPTIONS[0]


def _config_from_args(args, demo: bool) -> Config:
    # Start from the base config and override only what the caller
    # set. Rebuilding Config field by field here previously dropped
    # the loss weights, so a demo run silently trained with
    # flow_weight 1.0 instead of DEMO_CONFIG's 2.0 and could not
    # reproduce the recorded demo run; see tests/test_cli_config.py.
    base = DEMO_CONFIG if demo else FULL_CONFIG
    overrides = {"seed": args.seed}
    if args.image_size:
        overrides["image_size"] = args.image_size
    if args.batch_size:
        overrides["batch_size"] = args.batch_size
    if args.epochs:
        overrides["epochs"] = args.epochs
    if args.dataset_size:
        overrides["dataset_size"] = args.dataset_size
    return replace(base, **overrides)


def cmd_train(args):
    cfg = _config_from_args(args, demo=args.demo)
    os.makedirs(args.out, exist_ok=True)
    log = train(cfg, args.out)
    print(json.dumps({"train": log["config"], "seconds": log["seconds"]}, indent=2))
    return 0


def cmd_generate(args):
    cfg = _config_from_args(args, demo=args.demo)
    log = generate(cfg, args.checkpoints, args.prompt, args.seed, args.out)
    print(json.dumps(log, indent=2))
    return 0


def cmd_view_prep(args):
    import numpy as np

    sixd = np.load(args.input)["sixd"]
    paths = save_outputs(sixd, args.out)
    print(json.dumps({"view_prep": paths}, indent=2))
    return 0


def cmd_demo(args):
    """Recorded demo run: train at the reduced demo config, then generate
    the article's example prompt at a fixed seed."""
    cfg = _config_from_args(args, demo=True)
    train_dir = os.path.join(args.out, "checkpoints")
    gen_dir = os.path.join(args.out, "output")
    train_log = train(cfg, train_dir)
    gen_log = generate(cfg, train_dir, EXAMPLE_PROMPT, args.seed, gen_dir)
    summary = {
        "demo": "reduced 64x64 config, 20 epochs, 256 synthetic samples, seed 42. "
                "The full 256x256 100-epoch run is a documented longer run.",
        "config": describe(cfg),
        "train_seconds": train_log["seconds"],
        "final_epoch_losses": train_log["history"][-1],
        "generate": gen_log,
    }
    with open(os.path.join(args.out, "demo_log.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_controls(args):
    """Negative controls (P1): shuffled captions near chance, varied seeds
    differ, varied prompts differ."""
    import hashlib

    import numpy as np

    cfg = DEMO_CONFIG
    cfg.seed = args.seed
    from sixd.generate import _load_models

    device = cfg.resolve_device()
    models = _load_models(cfg, args.checkpoints, device)
    prompt = EXAMPLE_PROMPT

    def digest(prompt_text, seed):
        sixd, _ = generate_sixd(models, prompt_text, seed, device, cfg)
        return hashlib.sha256(np.ascontiguousarray(sixd).tobytes()).hexdigest(), sixd

    base_hash, base = digest(prompt, args.seed)
    seed_hash, _ = digest(prompt, args.seed + 1)
    prompt_hash, _ = digest(CAPTIONS[1], args.seed)
    result = {
        "prompt": prompt,
        "seed": args.seed,
        "base_sha256": base_hash,
        "varied_seed_sha256": seed_hash,
        "varied_seed_differs": seed_hash != base_hash,
        "varied_prompt_sha256": prompt_hash,
        "varied_prompt_differs": prompt_hash != base_hash,
    }
    gen_log_path = os.path.join(args.checkpoints, "..", "output", "generate_log.json")
    gen_log_path = os.path.normpath(gen_log_path)
    if os.path.isfile(gen_log_path):
        with open(gen_log_path, encoding="utf-8") as fh:
            gen_log = json.load(fh)
        result["match_score"] = gen_log["text_image_match_score"]
        result["shuffled_caption_match_mean"] = gen_log["shuffled_caption_match_mean"]
        result["shuffled_near_chance"] = (
            gen_log["shuffled_caption_match_mean"]
            < gen_log["text_image_match_score"]
        )
    with open(os.path.join(args.out, "controls_log.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="sixd",
        description="6D Image Generator: text prompt to six-channel image "
                    "(RGB plus depth plus motion flow).",
    )
    parser.add_argument("--demo", action="store_true",
                        help="use the reduced demo config (64x64, small epochs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--dataset-size", type=int, default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train the pipeline")
    p_train.add_argument("--out", required=True, help="checkpoint directory")
    p_train.set_defaults(func=cmd_train)

    p_gen = sub.add_parser("generate", help="generate a six-channel image")
    p_gen.add_argument("--checkpoints", required=True)
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("--out", required=True)
    p_gen.set_defaults(func=cmd_generate)

    p_view = sub.add_parser("view-prep", help="write viewer PNGs from a .npz")
    p_view.add_argument("--input", required=True)
    p_view.add_argument("--out", required=True)
    p_view.set_defaults(func=cmd_view_prep)

    p_demo = sub.add_parser("demo", help="recorded demo run (train + generate)")
    p_demo.add_argument("--out", required=True)
    p_demo.set_defaults(func=cmd_demo)

    p_ctrl = sub.add_parser("controls", help="negative controls")
    p_ctrl.add_argument("--checkpoints", required=True)
    p_ctrl.add_argument("--out", required=True)
    p_ctrl.set_defaults(func=cmd_controls)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
