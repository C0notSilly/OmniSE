# OmniSE

[English](README.md) | 中文

OmniSE 面向音视频问答，先让模型选出证据，再基于证据推理作答，并分别优化这两步。代码基于 [TRL](https://github.com/huggingface/trl) 0.28.0.dev0 实现。本次发布不含训练数据和模型权重。

| 路径 | 内容 |
| --- | --- |
| `trl/experimental/omnise/` | 训练器、奖励、采样和数据处理 |
| `examples/scripts/omnise/` | 数据校验、SFT、难例筛选和 RL 脚本 |

`OmniSETrainer` 继承 `GRPOTrainer`，`AVETSFTTrainer` 继承 `SFTTrainer`。其余为 TRL 原有文件，说明见 [README_TRL.md](README_TRL.md)。

## 安装

需要 Python 3.10 以上和 FFmpeg。

```bash
pip install -e ".[omnise,deepspeed]"
```

## 数据格式

训练数据暂未包含在内。使用自己的数据时，请准备 JSONL 标注，每行一条，下面是一个虚构的例子：

```json
{"sample_id": "demo-1", "question": "What happens?\nA. A bell rings\nB. A dog barks", "video": "videos/demo.mp4", "answer": "A. A bell rings", "answer_letter": "A", "required_signals": "AV", "events": [{"event_id": "E1", "time_span": "00:01-00:03", "visual_cue": "A red bell swings.", "audio_cue": "A bell rings.", "relation": "same_event"}], "reasoning_steps": [{"cites": ["E1"], "text": "The bell swings and rings."}]}
```

- `video` 是相对于 `--media_root` 的路径，视频需带音轨。
- 选择题必须填 `answer_letter`，开放题留空。
- `required_signals` 是回答所需的模态，取 `A`、`V` 或 `AV`。
- 缺失的视觉或音频线索写 `<none>`。
- `relation` 取 `visual_only`、`audio_only`、`same_event`、`parallel`、`audio_disambiguates_visual`、`visual_disambiguates_audio`、`before`、`after`、`offscreen_audio` 或 `AV`。

先校验标注并生成训练目标：

```bash
python examples/scripts/omnise/prepare_data.py annotations.jsonl --output train.jsonl
```

## 训练

筛选和 RL 需要两个 OpenAI 兼容的 judge 服务，地址包含 `/v1`：

```bash
export OMNISE_SEMANTIC_URL=http://localhost:8001/v1
export OMNISE_PROCESS_URL=http://localhost:8002/v1
```

以 8 卡为例：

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

- RL 每次更新使用 `--questions_per_update 32` 题，按所有 GPU 合计，须能被 GPU 数整除。每题 4 个证据分支，每个分支续写 4 次。
- SFT 每次更新的条数为 GPU 数乘以 `--gradient_accumulation_steps`，默认 4。
- 每轮末尾不足一次更新的题会被跳过，这是 TRL 采样器的行为。
- 多卡请用 ZeRO-2，暂不支持 ZeRO-3 和 vLLM。
- OmniSE 的参数见 [`omnise_config.py`](trl/experimental/omnise/omnise_config.py)，其余沿用 `GRPOConfig` 和 `SFTConfig`。

## 消融

以下参数用于 `omnise.py`：

| 设置 | 参数 |
| --- | --- |
| 不用分项奖励 | `--factorized False` |
| 不用路由 | `--routed False` |
| 不用 RAC | `--rac_weight 0` |
| 推理奖励换成词面 F1 | `--process_metric f1` |
| Plain GRPO 基线 | `--plain_grpo` |

## 许可

TRL 遵循 [Apache 2.0 许可](LICENSE)，引用信息见 [CITATION_TRL.cff](CITATION_TRL.cff)。
