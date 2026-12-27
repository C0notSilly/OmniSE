"""Select the questions that the SFT model answers poorly.

Set `OMNISE_SEMANTIC_URL` and `OMNISE_PROCESS_URL` to the judge services, then run

accelerate launch --num_processes 8 examples/scripts/omnise/select_hard.py \
    --model_name_or_path runs/sft --train_file train.jsonl --media_root media --output runs/hard.jsonl
"""

import json
from dataclasses import dataclass, field

import torch
from accelerate import PartialState
from accelerate.utils import gather_object, set_seed
from datasets import load_dataset
from transformers import GenerationConfig

from trl import TrlParser
from trl.experimental.omnise import JudgeArguments, load_model
from trl.experimental.omnise.modeling import build_inputs, move_inputs
from trl.experimental.omnise.prompts import SYSTEM_PROMPT
from trl.experimental.omnise.selection import measure, select_hard


@dataclass
class ScriptArguments:
    model_name_or_path: str = field(metadata={"help": "Model trained by sft.py."})
    train_file: list[str] = field(metadata={"help": "Records written by prepare_data.py."})
    media_root: str = field(metadata={"help": "Directory that video paths are relative to."})
    output: str = field(metadata={"help": "Output file in JSONL format."})
    num_rollouts: int = field(default=8, metadata={"help": "Completions sampled per question."})
    size: int = field(default=3000, metadata={"help": "Maximum number of questions to select."})
    max_accuracy: float = field(default=0.75, metadata={"help": "Accuracy that selected questions stay below."})
    max_completion_length: int = field(default=1280, metadata={"help": "Maximum number of tokens per completion."})
    temperature: float = field(default=1.0, metadata={"help": "Sampling temperature."})
    max_frames: int = field(default=32, metadata={"help": "Maximum number of frames per video."})
    max_pixels: int = field(default=100352, metadata={"help": "Maximum number of pixels per frame."})
    dtype: str = field(default="bfloat16", metadata={"help": "Data type of the model."})
    seed: int = field(default=42, metadata={"help": "Random seed."})


if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, JudgeArguments))
    args, judge_args = parser.parse_args_and_config()

    state = PartialState()
    judge = judge_args.build_judge()
    model, processor = load_model(args.model_name_or_path, dtype=args.dtype)
    model.to(state.device)
    dataset = load_dataset("json", data_files=args.train_file, split="train")
    generation_config = GenerationConfig(
        do_sample=True,
        temperature=args.temperature,
        top_k=0,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
    )

    metrics = []
    for index in range(state.process_index, len(dataset), state.num_processes):
        set_seed(args.seed + index)
        record = dataset[index]
        inputs = build_inputs(processor, record, args.media_root, SYSTEM_PROMPT, args.max_frames, args.max_pixels)
        metrics.append(
            measure(
                index,
                model,
                processor.tokenizer,
                move_inputs(inputs, state.device, getattr(torch, args.dtype)),
                record,
                judge,
                args.num_rollouts,
                args.max_completion_length,
                generation_config,
            )
        )
    metrics = gather_object(metrics)

    if state.is_main_process:
        selected, summary = select_hard(metrics, args.size, args.seed, args.max_accuracy)
        with open(args.output, "w", encoding="utf-8") as stream:
            for item in selected:
                stream.write(json.dumps(dataset[item.index], ensure_ascii=False) + "\n")
        print(json.dumps(summary, indent=2))
