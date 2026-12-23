# 7. Setup

[Back to the overview](README.md)

## Models

**Table 1: Models and where they appear.** The precision is that of the language model. The vision encoders ran in 16-bit.

| Model | Precision | Answer mode | Pages |
|---|---|---|---|
| Qwen3-VL-8B | 16-bit | Direct, and reasoning as a control | 1–5 |
| Qwen3-VL-32B | 4-bit (nf4) | Reasoning, up to 1,024 tokens | 1–4 |
| Qwen2.5-VL-7B | 16-bit | Direct; reasoning in the zoom test | 2, 3 |
| Pixel-Reasoner (`TIGER-Lab/PixelReasoner-RL-v1`) | 16-bit | Reasoning with a zoom tool | 3 |
| InternVL3.5-8B | 16-bit | Direct | 4, 5 |
| InternVL3.5-38B | 4-bit | Reasoning | 1, 3, 4 |
| InternVL3.5-GPT-OSS-20B | 16-bit | Reasoning | 1, 3 |
| Gemma-4-31B | 4-bit | Reasoning and direct | 1, 3 |
| Gemma-4-26B-A4B | 16-bit | Direct | 1 |
| Gemma-4-E4B | 16-bit | Up to 128 tokens | 5 |

Qwen3-VL-30B-A3B appears only as an encoder, on [page 3](03-ruled-out.md#encoder-two-encoders-compared).

## Drawings

- **Task 1:** 448 × 448 px, three lines and five letters, 100 drawings at each of nine gaps from 4 to 96 px. Two seeds of drawings. The final version balances the distance from S (within 5%) and the direction of the line end. See [page 2](02-shortcuts.md).
- **Task 2:** 448 px wide, one curve from S to E with eight coloured dots, 200 drawings. Neighbouring parts of the curve are 64 px apart, which is two Qwen tokens.
- **Cable photos:** the RealNLR set, 920 items from 175 photos for the resolution test, and 150 items for the training study.
- **Training drawings:** 1,000 per run, generated new for each run.

## Prompts

- **Task 1:** "Follow the line that starts at S. Which letter does it end at? Answer with one letter." Reasoning runs use the same question and ask for a final answer after the reasoning.
- **Task 2:** the model lists the eight colours in order from S. One prompt does not name the colours, and one names them in alphabetical order.
- **Readings inside the model:** the reply starts with "Final answer:", and the scores of the next token are read.

## Statistics

- **Intervals.** 95% bootstrap intervals that resample drawings, or photos for the cable photos, because items from the same photo are not independent.
- **Paired comparisons.** Two conditions on the same drawings are compared drawing by drawing.
- **Decision rules.** Written before each run, in a dated change log. Analyses without a rule are marked as exploratory.

## Hardware

- Inference ran on a server with two RTX 4090 cards, with the drawings split between them.
- The LoRA training ran on an A100 and needs about 18 GB of GPU memory. One adapter takes about 12 minutes to train.

## Code

The code, the drawing generators and the recorded scores are in the team's repository.
