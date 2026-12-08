"""Regression tests for the CLI config path.

Defect record (found Dec 8, 2026, in the TRL queue): the CLI's
_config_from_args rebuilt Config field by field and omitted the
loss weights, so every CLI run silently used flow_weight 1.0
instead of DEMO_CONFIG's documented 2.0, and a fresh demo run
could not reproduce the recorded demo run's config. The fix starts
from the base config and overrides only the fields the caller set.
These tests pin that behavior.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sixd.cli import _config_from_args  # noqa: E402
from sixd.config import DEMO_CONFIG, FULL_CONFIG  # noqa: E402


def _args(**overrides):
    base = dict(image_size=None, batch_size=None, epochs=None,
                dataset_size=None, seed=42)
    base.update(overrides)
    return argparse.Namespace(**base)


def test_demo_config_weights_survive_the_cli():
    cfg = _config_from_args(_args(), demo=True)
    assert cfg.flow_weight == DEMO_CONFIG.flow_weight == 2.0
    assert cfg.match_weight == DEMO_CONFIG.match_weight
    assert cfg.depth_weight == DEMO_CONFIG.depth_weight
    assert cfg.kl_weight == DEMO_CONFIG.kl_weight
    assert cfg.beta2 == DEMO_CONFIG.beta2
    assert cfg.image_size == 64 and cfg.epochs == 20
    assert cfg.batch_size == 8 and cfg.dataset_size == 256


def test_full_config_weights_survive_the_cli():
    cfg = _config_from_args(_args(), demo=False)
    assert cfg.flow_weight == FULL_CONFIG.flow_weight
    assert cfg.image_size == 256 and cfg.epochs == 100


def test_explicit_overrides_still_apply():
    cfg = _config_from_args(_args(epochs=3, image_size=32), demo=True)
    assert cfg.epochs == 3 and cfg.image_size == 32
    assert cfg.flow_weight == 2.0
