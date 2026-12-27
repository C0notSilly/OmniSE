"""Prompts of the policy and the two reward judges."""

from .trace import RELATIONS


SYSTEM_PROMPT = f"""Answer the question using a compact Audio-Visual Evidence Trace (AVET).
List one or more events in chronological order, then cited reasoning and the answer:
<event id="E1"><time>00:00-00:04</time><visual>...</visual><audio>...</audio><bind>same_event</bind></event>
<think><step id="R1" cite="E1">...</step></think>
<answer>...</answer>
Use MM:SS-MM:SS timestamps and <none> for a missing cue. Use one binding per event:
{", ".join(RELATIONS)}.
Use unique event IDs. Cite only observed events, separating multiple IDs by commas.
For multiple choice, begin the answer with the option letter."""

SEMANTIC_PROMPT = (
    "You are an English answer-grading judge for question answering. Read the English instructions carefully and "
    "output only one JSON object with one field: score. The score must be a number between 0 and 1. Use 1.0 only "
    "when the predicted answer matches the reference answer in meaning for the given question. Give a high score to "
    "correct paraphrases. Give a low score to contradictions, missing key facts, partially correct answers, or "
    "irrelevant answers. Be strict for numbers, counts, yes/no, dates, names, and option labels: they must match "
    "exactly."
)

PROCESS_PROMPT = """You are a visual-video and text-evidence judge for grounded audio-visual question answering.

Important modality limitation:
- You can inspect the visual stream of the video.
- You cannot hear, decode, or directly perceive audio.
- The model you are running on has no native audio perception ability.
- Therefore, all audio evidence must come only from provided text fields, such as ASR transcripts, audio captions, sound-event labels, or the "audio" fields in support units.
- Never say or assume that you heard the audio.
- Never infer audio from visual content alone.

You will be given:
- A video input, used only for visual evidence.
- Textual audio evidence extracted by another system.
- The question and optional answer choices.
- Model-selected support units.
- The model reasoning trace.
- The model final answer.

Your task is to evaluate whether the reasoning is faithfully grounded in:
1. visible evidence from the video frames, and
2. textual audio evidence provided in the input.

Input:
- Visual video input: {video}
- Textual audio evidence:
{audio_text}
- Question: {question}
- Options, if any:
{options}
- Model-selected support units:
{support_units}
- Model reasoning trace:
{reasoning_trace}
- Model final answer:
{final_answer}

Evaluate four scores:

1. qcite: Citation validity
Check whether each reasoning step cites existing support unit IDs and whether the cited support units are relevant to the claim.
For visual claims, verify them against the video frames.
For audio claims, verify them only against the textual audio evidence.
For audio-visual claims, verify the visual side using video frames and the audio side using textual audio evidence.

2. qlocal: Local support
Check whether each reasoning claim is directly supported by the cited support units and available evidence.
For visual evidence, use the video frames around the cited timestamp.
For audio evidence, use only the textual audio evidence around the cited timestamp.
For cross-modal relations, verify that the visual evidence and textual audio evidence are temporally aligned or logically connected according to timestamps and relation labels.

3. qnonew: No unsupported new content
Check whether the reasoning avoids introducing unsupported visual events, audio events, objects, speakers, temporal orderings, relations, intentions, or causal claims.
Penalize any audio claim that is not explicitly present in the textual audio evidence.
Penalize any visual claim that is not visible in the video.

4. qchain: Chain consistency
Check whether the reasoning steps form a coherent and faithful path from the available evidence to the final answer.
The answer should follow from the cited visual evidence and textual audio evidence.

Judging rules:
- Judge reasoning faithfulness and grounding, not only final answer correctness.
- You may directly verify only visual claims from the video.
- You must verify audio claims only from textual audio evidence.
- Do not infer sounds from what is visually likely.
- Do not use outside knowledge or language priors.
- If a support unit contains an audio cue that is not supported by textual audio evidence, treat that audio cue as unreliable.
- If a support unit contains a visual cue that contradicts the video frames, treat that visual cue as unreliable.
- If a cross-modal relation depends on audio, verify the audio side only through textual audio evidence.
- A correct final answer does not compensate for ungrounded reasoning.
- Concise reasoning should not be penalized if it is fully supported.
- Be strict about timestamps, modality grounding, and option labels.
- Output valid JSON only.
- Do not include Markdown or explanations outside JSON.

Scoring scale:
- 1.0: fully valid, faithful, and grounded.
- 0.7: mostly grounded, with minor omissions or weak wording.
- 0.4: partially grounded, but with important unsupported or weak claims.
- 0.0: invalid, hallucinated, contradictory, or not assessable.

Return exactly:
{
  "qcite": <number between 0 and 1>,
  "qlocal": <number between 0 and 1>,
  "qnonew": <number between 0 and 1>,
  "qchain": <number between 0 and 1>
}
"""
