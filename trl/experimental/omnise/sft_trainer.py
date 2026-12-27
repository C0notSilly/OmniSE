from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from datasets import Dataset
from torch import nn
from transformers import ProcessorMixin

from ...trainer.sft_config import SFTConfig
from ...trainer.sft_trainer import SFTTrainer
from .modeling import append_tokens, build_inputs, leave_loss_scaling_to_trainer
from .prompts import SYSTEM_PROMPT


@dataclass
class AVETCollator:
    """Build the inputs of one record. Only the completion contributes to the loss."""

    processor: ProcessorMixin
    media_root: str
    max_frames: int = 64
    max_pixels: int = 100352

    def __call__(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        if len(records) != 1:
            raise ValueError("Use per_device_train_batch_size=1 and gradient accumulation")
        (record,) = records
        tokenizer = self.processor.tokenizer
        inputs = build_inputs(self.processor, record, self.media_root, SYSTEM_PROMPT, self.max_frames, self.max_pixels)
        ids = tokenizer.encode(record["completion"], add_special_tokens=False)
        if ids[-1] != tokenizer.eos_token_id:
            ids.append(tokenizer.eos_token_id)
        batch = append_tokens(inputs, ids)
        labels = torch.full_like(batch["input_ids"], -100)
        labels[0, -len(ids) :] = batch["input_ids"][0, -len(ids) :]
        return {**batch, "labels": labels}


class AVETSFTTrainer(SFTTrainer):
    """
    [`SFTTrainer`] for AVET records with video and audio.

    Args:
        model (`PreTrainedModel`):
            Qwen2.5-Omni thinker, see [`load_model`].
        args ([`SFTConfig`]):
            Training configuration.
        data_collator ([`AVETCollator`]):
            Collator that reads the media.
        train_dataset ([`~datasets.Dataset`]):
            Records produced by `examples/scripts/omnise/prepare_data.py`.
        processing_class ([`~transformers.ProcessorMixin`]):
            Processor of the model.
    """

    _tag_names = ["trl", "sft", "omnise"]

    def __init__(
        self,
        model: nn.Module,
        args: SFTConfig,
        data_collator: AVETCollator,
        train_dataset: Dataset,
        processing_class: ProcessorMixin,
        **kwargs: Any,
    ):
        args.remove_unused_columns = False
        args.dataset_kwargs = {**(args.dataset_kwargs or {}), "skip_prepare_dataset": True}
        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            processing_class=processing_class,
            **kwargs,
        )
        # The thinker's forward takes extra keyword arguments but ignores `num_items_in_batch`, so the loss must still
        # be divided by the number of accumulation steps.
        self.model_accepts_loss_kwargs = False
        leave_loss_scaling_to_trainer(self.accelerator)

    def _prepare_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        inputs = super()._prepare_inputs(inputs)
        for key in ("input_features", "pixel_values_videos"):
            inputs[key] = inputs[key].to(self.model.dtype)
        return inputs
