"""Selection of hard questions for RL from the rollouts of the SFT model."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any

import torch
from torch import nn
from transformers import GenerationConfig

from .judges import Judge
from .objective import support_total
from .rewards import score_answer, score_support
from .rollout import generate_flat
from .trace import parse_trace


@dataclass(frozen=True)
class Difficulty:
    """Mean answer and support rewards of the rollouts of one question."""

    index: int
    accuracy: float
    support: float


@torch.no_grad()
def measure(
    index: int,
    model: nn.Module,
    tokenizer: Any,
    inputs: dict[str, Any],
    record: dict[str, Any],
    judge: Judge,
    count: int,
    max_length: int,
    config: GenerationConfig,
) -> Difficulty:
    """Sample `count` completions and score them."""
    outputs = generate_flat(model, inputs, count, max_length, config)
    traces = [parse_trace(tokenizer.decode(ids, skip_special_tokens=True)) for ids in outputs]
    signals = record["required_signals"]
    return Difficulty(
        index,
        fmean(score_answer(trace, record, judge) for trace in traces),
        fmean(support_total(score_support(trace, record, judge), signals) for trace in traces),
    )


def select_hard(
    metrics: Sequence[Difficulty], size: int, seed: int, max_accuracy: float = 0.75
) -> tuple[list[Difficulty], dict[str, float | int]]:
    """Draw questions with accuracy below `max_accuracy` and support below the mean of all questions."""
    ordered = sorted(metrics, key=lambda m: m.index)
    if not ordered or len({m.index for m in ordered}) != len(ordered):
        raise ValueError("Expected one measurement per input")
    mean = fmean(m.support for m in ordered)
    hard = [m for m in ordered if m.accuracy < max_accuracy and m.support < mean]
    selected = random.Random(seed).sample(hard, min(size, len(hard)))
    return selected, {
        "seed": seed,
        "total": len(ordered),
        "mean_support": mean,
        "candidates": len(hard),
        "selected": len(selected),
    }
