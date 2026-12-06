"""6D Image Generator: configuration.

Hyperparameters follow the article (June 23, 2023): IMAGE_SIZE 256,
LATENT_SIZE 128, BATCH_SIZE 64, EPOCHS 100, LR 0.0002, BETA1 0.5, Adam,
CUDA if available else CPU. The recorded demo run uses the reduced
demo config below so it finishes in minutes on CPU; the reduction is
recorded in the run log and the full 256x256 100-epoch run is a
documented longer run, not a hidden default.
"""

from dataclasses import dataclass, field


@dataclass
class Config:
    image_size: int = 256
    latent_size: int = 128
    batch_size: int = 64
    epochs: int = 100
    lr: float = 0.0002
    beta1: float = 0.5
    beta2: float = 0.999
    seed: int = 42
    dataset_size: int = 1024
    num_workers: int = 0
    device: str = "auto"
    out_dir: str = "runs"
    # Text-image matching loss weight and depth/flow supervision weights.
    match_weight: float = 1.0
    depth_weight: float = 1.0
    flow_weight: float = 1.0
    kl_weight: float = 1.0
    # Base channel width of the conv stacks. The article prints 32/64/128/256
    # style widths; v1 keeps the same pattern at a smaller width so the
    # demo config trains in minutes on CPU.
    base_channels: int = 32

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"


DEMO_CONFIG = Config(
    image_size=64,
    latent_size=128,
    batch_size=8,
    epochs=20,
    lr=0.0002,
    beta1=0.5,
    seed=42,
    dataset_size=256,
    base_channels=32,
    # Flow is supervised on a mostly-zero target, so its loss needs a
    # higher weight than the other terms to keep the background quiet.
    flow_weight=2.0,
)

FULL_CONFIG = Config()


def describe(config: Config) -> dict:
    return {
        "image_size": config.image_size,
        "latent_size": config.latent_size,
        "batch_size": config.batch_size,
        "epochs": config.epochs,
        "lr": config.lr,
        "beta1": config.beta1,
        "beta2": config.beta2,
        "seed": config.seed,
        "dataset_size": config.dataset_size,
        "base_channels": config.base_channels,
        "match_weight": config.match_weight,
        "depth_weight": config.depth_weight,
        "flow_weight": config.flow_weight,
        "kl_weight": config.kl_weight,
        "device": config.resolve_device(),
    }
