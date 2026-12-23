# 1. Background: the tasks and the models

[Back to the overview](README.md)

1. [Task 1: name the end of the line](#task-1-name-the-end-of-the-line)
2. [Task 2: list the dots along a curve](#task-2-list-the-dots-along-a-curve)
3. [Measures](#measures)
4. [Five models on Task 1](#five-models-on-task-1)
5. [Effect of the gap](#effect-of-the-gap)
6. [How the models fail](#how-the-models-fail)

## Task 1: name the end of the line

![A drawing of Task 1](figures/task.png)

**Figure 1: A drawing of Task 1.** The model follows the line from S and names the letter at its other end.

Each drawing is 448 × 448 px and has three lines and five letters. The prompt is:

> Follow the line that starts at S. Which letter does it end at? Answer with one letter.

**Three lines.**

- The *correct line* leads from S to the answer.
- The *neighbour line* runs beside the correct line for a 160 px stretch. The gap between the two is 4 to 96 px. One image token of Qwen3-VL covers 32 px, so 96 px is about three tokens.
- The *decoy line* lies apart and ends at the matched decoy.

**Balanced shortcuts.** The 900 drawings of Task 1 are built so that two known shortcuts point to the answer only half of the time. [Page 2](02-shortcuts.md) explains why this was needed. There are 100 drawings at each of nine gaps: 4, 8, 12, 16, 24, 32, 48, 64 and 96 px. Chance is 20%.

## Task 2: list the dots along a curve

![A drawing of Task 2](figures/task2.png)

**Figure 2: A drawing of Task 2.** From S, the model lists the dots in order along the curve.

Each drawing has one black curve from a box S to a box E, with eight coloured dots on it. There is no second line. The model lists the eight colours in the order of the curve.

At each step, the model chooses between the next dot on the curve and the other unused dots. Only some steps can separate the curve from the distance: those where the next dot is **not** the nearest unused dot. There are 634 such steps in the 200 drawings.

## Measures

**Table 1: The measures.**

| Measure | Task | What it counts |
|---|---|---|
| Accuracy | 1 | Share of replies that name the answer |
| D | 1 | Share of answer picks minus share of matched-decoy picks, in points |
| Correct streak | 2 | Correct dots from S, before the first mistake. From 0 to 8 |
| Next over nearest | 2 | At the steps where the next dot is not the nearest, the share where the next dot scores above the nearest dot |
| Correct picks | 2 | At every step, the share where the next dot scores highest of all unused dots |

**Why D, and not accuracy alone.** A model that only looks at the distance from S treats the answer and the matched decoy alike, so its D is near 0. A model that follows the line has a D well above 0. Accuracy cannot separate the two, because other shortcuts can raise it.

## Five models on Task 1

**Table 2: Five models on the 900 drawings of Task 1.** Chance is about 20%. D is in points with 95% intervals. The decision follows a rule fixed before each run: the line is followed if the interval of D lies above +10 points, and the shortcuts explain the result if it lies below +10. Bold marks the best model.

| Model and answer mode | Accuracy | Decoy picks | D | Decision |
|---|---|---|---|---|
| **Gemma-4-31B, reasoning** | **57%** | **1%** | **+56.0 [+52.6, +59.2]** | Follows the line |
| Gemma-4-31B, direct | 46% | 4% | +41.1 [+37.6, +44.8] | Follows the line |
| Gemma-4-26B-A4B, direct | 37% | 15% | +22.1 [+17.7, +26.7] | Follows the line, but see below |
| Qwen3-VL-32B, reasoning | 39% | 24% | +15.2 [+9.9, +20.1] | Inconclusive |
| InternVL3.5-38B, reasoning | 35% | 21% | +14.4 [+9.7, +19.2] | Inconclusive |
| Qwen3-VL-8B, direct | 29% | 21% | +7.4 [+3.0, +12.1] | No rule |
| InternVL3.5-GPT-OSS-20B, reasoning | 18% | 20% | −2.0 [−6.1, +2.1] | Shortcuts explain it |

**Gemma-4-31B follows the line.** It is the only model that passes the rule clearly, and it also passes without written reasoning. It ran in 4-bit, like Qwen3-VL-32B, and has about the same size. So following the line is possible for a VLM of this size.

**InternVL3.5-38B behaves like Qwen3-VL-32B.** The two share a language model from the Qwen3 family but have different vision encoders. Their D is nearly the same.

**InternVL3.5-GPT-OSS-20B is at chance.** Also, 10.6% of its replies are invalid, mostly because it says that the line ends at S again.

**Gemma-4-26B-A4B passes the rule without the pattern of tracing.** Its accuracy hardly changes with the gap, and it still uses the local shortcuts (Tables 3 and 4). So its D probably comes only in part from the line. This also shows a weakness of the rule, which does not look at the gap.

**Two halves of the drawings.** In half of the drawings the answer is farther from S than the matched decoy, and in the other half it is nearer. A model that ignores the shortcuts gets the same D in both halves.

**Table 3: D in each half.** In points. No intervals were recorded for this table.

| Model and answer mode | Answer farther | Answer nearer |
|---|---|---|
| **Gemma-4-31B, reasoning** | **+56.4** | **+55.6** |
| Gemma-4-31B, direct | +45.3 | +36.7 |
| Gemma-4-26B-A4B, direct | +29.8 | +14.1 |
| InternVL3.5-38B, reasoning | +23.5 | +5.0 |
| Qwen3-VL-32B, reasoning | +24.4 | +5.7 |
| Qwen3-VL-8B, direct | +19.6 | −5.2 |

**Only Gemma-4-31B with reasoning ignores the shortcuts.** All the other models prefer the answer more when it is the farther letter.

## Effect of the gap

![Accuracy by gap for five runs](figures/accuracy_by_gap.png)

**Figure 3: Accuracy by gap.** 100 drawings per point. Only Gemma-4-31B rises to a high accuracy at wide gaps.

**Table 4: Accuracy by gap, in percent.**

| Gap (px) | 4 | 8 | 12 | 16 | 24 | 32 | 48 | 64 | 96 |
|---|---|---|---|---|---|---|---|---|---|
| Gemma-4-31B, reasoning | 31 | 33 | 35 | 32 | 48 | 66 | 82 | 93 | 92 |
| Gemma-4-31B, direct | 10 | 16 | 22 | 27 | 45 | 62 | 67 | 75 | 86 |
| Gemma-4-26B-A4B, direct | 32 | 28 | 35 | 24 | 39 | 47 | 45 | 40 | 44 |
| InternVL3.5-38B, reasoning | 16 | 21 | 34 | 37 | 45 | 45 | 33 | 34 | 51 |
| Qwen3-VL-32B, reasoning | 21 | 30 | 30 | 29 | 36 | 54 | 49 | 48 | 56 |

**Gemma-4-31B needs a wide gap.** Below 24 px it is not better than the other models. Then its accuracy rises steeply. This is what a model that follows the line should show, because two close lines are hard to tell apart.

**A possible role of the token size.** One image token of Gemma covers 48 px, so the rise comes at a gap of about half a token to one token. No test changed the token size, so this is only a guess.

## How the models fail

A wrong letter shows how a model fails. A model that follows the line and slips ends on the neighbour line. A model that guesses from positions often ends on the decoy line, which never comes close to the correct line.

**Table 5: Share of picks by line.** With reasoning. Each cell gives Gemma-4-31B / Qwen3-VL-32B / InternVL3.5-38B, in percent. Bold marks the main finding.

| Gap | Answer | Neighbour line, far end | Neighbour line, start | Decoy line |
|---|---|---|---|---|
| 4–16 px | 34 / 28 / 28 | 39 / 15 / 10 | 27 / 25 / 28 | **0** / 32 / 33 |
| 24–32 px | 57 / 45 / 45 | 28 / 10 / 9 | 11 / 12 / 17 | **4** / 33 / 30 |
| 48–96 px | 89 / 51 / 40 | 6 / 3 / 5 | 1 / 5 / 18 | **4** / 41 / 37 |

**Gemma fails by changing to the neighbour line.** At small gaps, nearly all its wrong picks lie on the neighbour line, and it almost never picks the decoy line.

**Qwen3-VL-32B and InternVL3.5-38B fail by position.** They pick a letter of the decoy line in about a third of the drawings. At wide gaps, Qwen3-VL-32B does this even more often. A slip from the correct line cannot explain these picks.
