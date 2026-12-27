# OmniSE

English | [中文](README_zh.md)

OmniSE is a training framework for audio-video question answering. The model first selects evidence, then reasons from it, and the two steps are optimized separately. The code builds on [TRL](https://github.com/huggingface/trl) 0.28.0.dev0. This release does not include training data or model weights.

| Path | Content |
| --- | --- |
| `trl/experimental/omnise/` | Trainers, rewards, rollout and data handling |
| `examples/scripts/omnise/` | Scripts for data validation, SFT, hard question selection and RL |

`OmniSETrainer` extends `GRPOTrainer` and `AVETSFTTrainer` extends `SFTTrainer`. The remaining files come from TRL, see [README_TRL.md](README_TRL.md).

## Installation

Requires Python 3.10 or later and FFmpeg.

```bash
pip install -e ".[omnise,deepspeed]"
```

## Data format

The training data is not included. To use your own, write annotations in JSONL format, one per line. This example is made up:

```json
{"sample_id": "demo-1", "question": "What happens?\nA. A bell rings\nB. A dog barks", "video": "videos/demo.mp4", "answer": "A. A bell rings", "answer_letter": "A", "required_signals": "AV", "events": [{"event_id": "E1", "time_span": "00:01-00:03", "visual_cue": "A red bell swings.", "audio_cue": "A bell rings.", "relation": "same_event"}], "reasoning_steps": [{"cites": ["E1"], "text": "The bell swings and rings."}]}
```

- `video` is relative to `--media_root`. The video needs an audio track.
- `answer_letter` is required for multiple-choice questions and empty for open-ended ones.
- `required_signals` names the modalities the answer needs: `A`, `V` or `AV`.
- Use `<none>` for a missing visual or audio cue.
- `relation` is one of `visual_only`, `audio_only`, `same_event`, `parallel`, `audio_disambiguates_visual`, `visual_disambiguates_audio`, `before`, `after`, `offscreen_audio` or `AV`.

Validate the annotations and generate the training targets:

```bash
python examples/scripts/omnise/prepare_data.py annotations.jsonl --output train.jsonl
```

## Training

Selection and RL need two OpenAI-compatible judge services. The URLs include `/v1`:

```bash
export OMNISE_SEMANTIC_URL=http://localhost:8001/v1
export OMNISE_PROCESS_URL=http://localhost:8002/v1
```

With 8 GPUs:

```bash
CONFIG=examples/accelerate_configs/deepspeed_zero2.yaml

accelerate launch --config_file $CONFIG examples/scripts/omnise/sft.py \
  --model_name_or_path Qwen/Qwen2.5-Omni-7B \
  --train_file train.jsonl --media_root media --output_dir runs/sft

accelerate launch --num_processes 8 examples/scripts/omnise/select_hard.py \
  --model_name_or_path runs/sft \
  --train_file train.jsonl --media_root media --output runs/hard.jsonl

accelerate launch --config_file $CONFIG examples/scripts/omnise/omnise.py \
  --model_name_or_path runs/sft \
  --train_file runs/hard.jsonl --media_root media --output_dir runs/omnise
```

- Each RL update uses `--questions_per_update 32` questions, summed over all GPUs. The number must be divisible by the number of GPUs. Each question gets 4 evidence branches with 4 continuations each.
- Each SFT update uses `--gradient_accumulation_steps` records per GPU, 4 by default.
- Questions left over at the end of an epoch that do not fill an update are skipped. This is how the TRL sampler works.
- Use ZeRO-2 on multiple GPUs. ZeRO-3 and vLLM are not supported yet.
- The options of OmniSE are listed in [`omnise_config.py`](trl/experimental/omnise/omnise_config.py). All others come from `GRPOConfig` and `SFTConfig`.

## Ablations

These options apply to `omnise.py`:

| Setting | Option |
| --- | --- |
| No factorized rewards | `--factorized False` |
| No routed credit | `--routed False` |
| No RAC | `--rac_weight 0` |
| Token F1 as the reasoning reward | `--process_metric f1` |
| Plain GRPO baseline | `--plain_grpo` |

## License

TRL is licensed under [Apache 2.0](LICENSE). See [CITATION_TRL.cff](CITATION_TRL.cff) to cite it.
