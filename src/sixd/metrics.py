"""Metrics for the demo run and the negative controls.

Depth mean absolute error and flow endpoint error are measured against
the synthetic ground truth of the scene with the same caption. The
text-image match score is the cosine similarity between the prompt
embedding and the pooled embedding of the generated RGB image. Chance
level for the match score is the mean cosine against shuffled captions.
"""

from __future__ import annotations

import numpy as np
import torch


def depth_mae(pred_depth, true_depth) -> float:
    return float(np.mean(np.abs(np.asarray(pred_depth) - np.asarray(true_depth))))


def flow_endpoint_error(pred_flow, true_flow) -> float:
    diff = np.asarray(pred_flow, dtype=np.float64) - np.asarray(true_flow, dtype=np.float64)
    return float(np.mean(np.sqrt(np.sum(diff ** 2, axis=-1))))


def match_score(text_embedding, image_embedding) -> float:
    a = torch.as_tensor(text_embedding, dtype=torch.float32).flatten()
    b = torch.as_tensor(image_embedding, dtype=torch.float32).flatten()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())


def tensor_bytes_equal(a: bytes, b: bytes) -> bool:
    return a == b
