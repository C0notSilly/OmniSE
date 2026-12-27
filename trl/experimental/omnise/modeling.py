"""Qwen2.5-Omni loading and audio-video inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator, DistributedType
from torch import Tensor, nn
from torch.nn import functional as F


def load_model(name: str, dtype: str | torch.dtype = "float32", train_towers: bool = False) -> tuple[nn.Module, Any]:
    """Load the thinker and its processor. The vision and audio towers are frozen by default.

    Keep `float32` weights with mixed precision when training: at RL learning rates, updates to `bfloat16` weights
    are lost to rounding.
    """
    from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

    processor = Qwen2_5OmniProcessor.from_pretrained(name)
    dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(name, dtype=dtype)
    if not train_towers:
        model.visual.requires_grad_(False)
        model.audio_tower.requires_grad_(False)
    return model, processor


def build_inputs(
    processor: Any,
    record: dict[str, Any],
    media_root: str | Path,
    system_prompt: str,
    max_frames: int,
    max_pixels: int,
    fps: float = 2.0,
) -> dict[str, Any]:
    """Prepare the prompt of one record with its video and audio track."""
    from qwen_omni_utils import process_mm_info

    video = {
        "type": "video",
        "video": str(Path(media_root) / record["video"]),
        "fps": fps,
        "max_frames": max_frames,
        "max_pixels": max_pixels,
    }
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [video, {"type": "text", "text": record["question"]}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    audio, images, videos, sampling = process_mm_info(messages, use_audio_in_video=True, return_video_kwargs=True)
    hop = processor.feature_extractor.hop_length
    samples = ((len(audio[0]) + hop - 1) // hop) * hop
    batch = processor(
        text=[text],
        audio=audio,
        images=images,
        videos=videos,
        text_kwargs={"padding": True, "padding_side": "left"},
        audio_kwargs={
            "sampling_rate": 16000,
            "return_attention_mask": True,
            "truncation": False,
            "max_length": samples,
        },
        videos_kwargs={
            "use_audio_in_video": True,
            "fps": float(sampling["fps"][0]),
            "do_sample_frames": False,
            "do_resize": False,
        },
        return_tensors="pt",
    )
    if "input_features" not in batch or "pixel_values_videos" not in batch:
        raise ValueError(f"Missing audio or video for {video['video']}")
    return {**batch, "use_audio_in_video": True}


def leave_loss_scaling_to_trainer(accelerator: Accelerator) -> None:
    """Stop Accelerate from dividing the loss by the accumulation steps, which the trainer already does.

    Transformers 5.2 passes the accumulation steps to Accelerate as well, so the loss would be divided twice.
    Accelerate does not scale the loss under DeepSpeed.
    """
    if accelerator.distributed_type != DistributedType.DEEPSPEED:
        accelerator.gradient_accumulation_steps = 1


def move_inputs(inputs: dict[str, Any], device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    """Move inputs to the device and cast the audio and video features to the model's dtype."""
    return {
        key: value.to(device, dtype=dtype if value.is_floating_point() and key != "video_second_per_grid" else None)
        if isinstance(value, Tensor)
        else value
        for key, value in inputs.items()
    }


def append_tokens(inputs: dict[str, Any], ids: list[int]) -> dict[str, Any]:
    prompt, mask = inputs["input_ids"], inputs["attention_mask"]
    if prompt.shape[0] != 1:
        raise ValueError("Expected a single prompt")
    return {
        **inputs,
        "input_ids": torch.cat((prompt, prompt.new_tensor([ids])), dim=1),
        "attention_mask": torch.cat((mask, mask.new_ones((1, len(ids)))), dim=1),
    }


def token_logps(model: nn.Module, inputs: dict[str, Any], ids: list[int], *, temperature: float = 1.0) -> Tensor:
    """Log-probability of each completion token given the prompt and the tokens before it."""
    if not ids or temperature <= 0:
        raise ValueError("Expected nonempty completion and positive temperature")
    batch = append_tokens(inputs, ids)
    logits = model(**batch, use_cache=False, return_dict=True).logits[0, -len(ids) - 1 : -1].float()
    return -F.cross_entropy(logits / temperature, batch["input_ids"][0, -len(ids) :], reduction="none")
