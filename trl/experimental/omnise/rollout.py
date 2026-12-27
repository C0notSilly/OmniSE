"""Support-Tree Rollout (STR)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from transformers import GenerationConfig

from .modeling import append_tokens


@dataclass(frozen=True)
class Leaf:
    """A completion. Its first `prefix_length` tokens are the support shared by the branch."""

    branch: int
    continuation: int
    prefix_length: int
    ids: list[int]


@dataclass(frozen=True)
class _ThinkBoundary:
    tokenizer: Any
    offset: int

    def __call__(self, input_ids: Tensor, scores: Any, **kwargs: Any) -> Tensor:
        start = max(self.offset, input_ids.shape[1] - 16)
        tail = self.tokenizer.decode(input_ids[0, start:].tolist(), skip_special_tokens=True)
        return torch.tensor(["<think>" in tail.lower()], device=input_ids.device)


@contextmanager
def _evaluating(model: nn.Module) -> Iterator[None]:
    training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(training)


def _sample(
    model: nn.Module,
    inputs: dict[str, Any],
    budget: int,
    config: GenerationConfig,
    boundary: _ThinkBoundary | None = None,
) -> list[int]:
    generated = model.generate(
        **inputs,
        generation_config=config,
        max_new_tokens=budget,
        stopping_criteria=[boundary] if boundary else [],
        disable_compile=True,
    )
    return generated[0, inputs["input_ids"].shape[1] :].tolist()


@torch.no_grad()
def generate_tree(
    model: nn.Module,
    tokenizer: Any,
    inputs: dict[str, Any],
    branches: int,
    continuations: int,
    max_support_length: int,
    max_continuation_length: int,
    config: GenerationConfig,
) -> list[Leaf]:
    """Sample support branches up to `<think>`, then several continuations of each branch.

    A branch that never reaches `<think>` gets no continuation, so its leaves hold the support alone.
    """
    boundary = _ThinkBoundary(tokenizer, inputs["input_ids"].shape[1])
    leaves = []
    with _evaluating(model):
        prefixes = [_sample(model, inputs, max_support_length, config, boundary) for _ in range(branches)]
        for branch, prefix in enumerate(prefixes):
            complete = "<think>" in tokenizer.decode(prefix, skip_special_tokens=True).lower()
            seeded = append_tokens(inputs, prefix)
            for q in range(continuations):
                suffix = _sample(model, seeded, max_continuation_length, config) if complete else []
                leaves.append(Leaf(branch, q, len(prefix), prefix + suffix))
    return leaves


@torch.no_grad()
def generate_flat(
    model: nn.Module, inputs: dict[str, Any], count: int, max_length: int, config: GenerationConfig
) -> list[list[int]]:
    """Sample independent completions."""
    with _evaluating(model):
        return [_sample(model, inputs, max_length, config) for _ in range(count)]
