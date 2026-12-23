# 5. The check: training a few layers of the language model

[Back to the overview](README.md)

If the line is lost after the middle layers of the language model, training the layers before that point should help. And if the encoder already delivers the line, the encoder can stay frozen. This is the only part of the project that trains a model.

1. [Method](#method)
2. [Main result: Task 1](#main-result-task-1)
3. [Five more tests](#five-more-tests)
4. [Does the gain come from the line?](#does-the-gain-come-from-the-line)
5. [Narrow and varied training](#narrow-and-varied-training)
6. [What stays hard](#what-stays-hard)
7. [Early or middle layers](#early-or-middle-layers)
8. [A bias that remains](#a-bias-that-remains)
9. [What the results mean](#what-the-results-mean)

## Method

**Adapter.** LoRA with rank 16 on the attention projections of eight language-model layers, with 3.4 million weights in Qwen3-VL-8B. The rest of the model, and the vision encoder, do not change.

**Three layer groups.** The language model of Qwen3-VL-8B and InternVL3.5-8B has 36 layers, counted from 0. Gemma-4-E4B has 42.

| Group | Qwen3-VL-8B and InternVL3.5-8B | Gemma-4-E4B |
|---|---|---|
| Early | 4–11 | 6–13 |
| Middle | 12–19 | 14–21 |
| Late, the control | 24–31 | 30–37 |

The late group shows what any training of eight layers gives, with the same data and the same budget.

**Training drawings.** 1,000 new drawings, each used once.

- **Varied training,** the main one: curves and straight lines, with 0 to 8 crossings and 5 to 17 markers. The markers are dots, shapes or letters. The drawing style and the question also change.
- **Narrow training:** only drawings of Task 2.

**Runs.** Qwen3-VL-8B ran the varied training twice, with different training drawings, order and starting weights. InternVL3.5-8B and Gemma-4-E4B ran once.

**Tests.** No test drawing was used for training.

**Rules.** Fixed before each run. A layer group *works* on a test if it beats both the untrained model and the late group, in every run, with 95% intervals above zero.

## Main result: Task 1

![The LoRA figure of the poster](figures/fix.png)

**Figure 1: The figure of the poster.** Correct replies on the 900 drawings of Task 1, by trained layers.

**Table 1: Correct replies on Task 1.** Percent, 900 drawings, chance 20%. Qwen3-VL-8B gives run 1 / run 2. Bold marks the groups that pass all three rules below.

| Model | Untrained | Early | Middle | Late |
|---|---|---|---|---|
| Qwen3-VL-8B | 28.6 | **69.8 / 70.0** | **65.3 / 62.0** | 25.6 / 23.4 |
| InternVL3.5-8B | 36.0 | **67.0** | **70.4** | 34.1 |
| Gemma-4-E4B | 22.8 | **48.8** | **56.4** | 22.0 |

**Table 2: D on Task 1.** In points, with 95% intervals.

| Model | Untrained | Early | Middle | Late |
|---|---|---|---|---|
| Qwen3-VL-8B, run 1 | +6.8 [+2.2, +11.3] | +64.7 [+61.0, +68.6] | +56.9 [+52.7, +61.0] | +1.8 [−2.8, +6.1] |
| Qwen3-VL-8B, run 2 | | +64.3 [+60.4, +68.2] | +54.1 [+49.9, +58.3] | +0.2 [−4.3, +4.8] |
| InternVL3.5-8B | +18.1 [+13.6, +22.7] | +63.6 [+60.0, +67.0] | +67.2 [+63.8, +70.9] | +14.2 [+9.7, +18.9] |
| Gemma-4-E4B | −0.7 [−5.1, +3.8] | +36.6 [+32.0, +41.0] | +47.8 [+43.3, +52.2] | −4.1 [−8.8, +0.6] |

**Three rules, fixed before each run.**

1. The interval of D lies above +10 points.
2. D is above both the untrained model and the late group.
3. There is a lead both when the answer is farther from S than the decoy and when it is nearer.

The early and the middle groups pass all three in every model and every run. The late group passes none.

**The place of training matters.** The same data and the same budget on the late layers give no gain in any model. So the gain is not just the effect of fine-tuning.

**Gemma's late layers.** Gemma-4-E4B's layers 24 to 41 reuse the keys and values of earlier layers, so only two of the four projections can be trained there. To be fair, we also trained the middle layers with these two projections alone. They still reach 54.0%, with D = +44.8 [+40.2, +49.1], 48.9 points [+43.6, +54.1] above the late group.

**Gemma is a late addition.** It ran once, on the day of the results freeze. Its rules were written before the run.

## Five more tests

These tests cover Qwen3-VL-8B with the varied training.

**Table 3: The five tests.**

| Test | Task | Drawings | Chance |
|---|---|---|---|
| TraversalBench | List up to 17 markers along a path that may cross itself | 180 | – |
| Matched decoy | Version 2 of Task 1 (see [page 2](02-shortcuts.md)) | 450 | 20% |
| Three letters on S's side | Version 1 of Task 1, where the side shortcut fails | 75 | 20% |
| Spirals | List eight dots along a spiral | 150 | – |
| Cable photos | Real photos: name the point on the same cable as R | 150 | 31.7% |

TraversalBench is a benchmark of another group ([arXiv 2604.10999](https://arxiv.org/abs/2604.10999)). Its drawing code is not public, so we drew the drawings again from its description. TraversalBench counts the share of list positions with the correct marker, and the spirals count replies with the whole order correct.

![Scores on the five tests by trained layers](figures/lora_five_tests.png)

**Figure 2: Scores on the five tests.** The bars show the mean of the two runs, and the dots show each run.

**Table 4: Scores on the five tests.** Percent, as run 1 / run 2. Bold marks the groups that work by the rule.

| Test | Untrained | Early | Middle | Late |
|---|---|---|---|---|
| TraversalBench | 26.9 | **50.0 / 52.5** | **58.8 / 60.4** | 27.2 / 28.4 |
| Matched decoy | 20.9 | **63.3 / 61.3** | **57.6 / 54.2** | 22.9 / 25.1 |
| Three letters on S's side | 9.3 | **62.7 / 54.7** | **44.0 / 48.0** | 12.0 / 16.0 |
| Spirals | 22.0 | 25.3 / 40.7 | **56.7 / 53.3** | 19.3 / 17.3 |
| Cable photos | 39.3 | 38.7 / 39.3 | 41.3 / 44.7 | 41.3 / 38.7 |

**Table 5: Gain of the middle group over the late group.** In points, with 95% intervals over the test drawings, or over the photos for the last row. Bold marks the test without a gain.

| Test | Run 1 | Run 2 |
|---|---|---|
| TraversalBench | +31.6 [+26.2, +37.0] | +31.9 [+27.1, +36.9] |
| Matched decoy | +34.7 [+29.6, +39.8] | +29.1 [+23.6, +34.2] |
| Three letters on S's side | +32.0 [+21.3, +42.7] | +32.0 [+20.0, +45.3] |
| Spirals | +37.3 [+29.3, +46.0] | +36.0 [+26.7, +45.3] |
| **Cable photos** | **+0.0 [−8.1, +8.4]** | **+6.0 [−1.6, +14.2]** |

**Drawings: a clear gain.** Training the middle group helps on all four synthetic tests, and the second run repeats it. The gain is much larger than the difference between the two runs.

**Cable photos: no firm gain.** Neither run shows one. We do not know why. The encoder may not deliver the line in photos, or the language model may not use it there.

## Does the gain come from the line?

A trained model could also learn habits that need no line, such as a preference for the nearest marker. So we removed the line from the TraversalBench drawings and left the markers.

**Table 6: TraversalBench with and without the line.** Percent of correct positions, run 1. *Nearest marker* always goes to the closest marker not yet visited. Bold marks the scores with the line.

| Model | With the line | Without the line |
|---|---|---|
| Middle group trained | **58.8** | 24.2 |
| Early group trained | **50.0** | 24.6 |
| Untrained | **26.9** | – |
| Nearest marker | 31.1 | 31.1 |

**The gain comes from the line.** Without it, both trained models fall to about the score of the untrained model, below the nearest-marker rule. No interval was recorded for this comparison.

**After training, the model relies on the line far more.** On Task 2, erasing the line costs the untrained Qwen3-VL-8B about 9 points of correct picks, and the trained ones 39 to 43. After the narrow training on Task 2 itself, its correct picks with the line rise from 60% to 99% with the middle group, and to only 67% with the late group.

**It uses the line through the tokens around it.** In the trained Qwen3-VL-8B, blocking the line tokens alone removes only 8 to 11% of the line's gain. Blocking them together with the neighbouring blank tokens removes 67 to 70%. This fits [page 4](04-where-lost.md#which-tokens-carry-the-line), where the encoder spreads the line into those tokens. The double block covers 146 of the 196 image tokens, so it does not locate the information precisely.

## Narrow and varied training

**Table 7: Narrow and varied training.** Percent, middle group, Qwen3-VL-8B. The narrow training ran once. Bold marks the better training for each test.

| Test | Untrained | Narrow | Varied, two runs |
|---|---|---|---|
| TraversalBench | 26.9 | 26.5 | **58.8 / 60.4** |
| Matched decoy | 20.9 | **70.0** | 57.6 / 54.2 |
| Three letters on S's side | 9.3 | **70.7** | 44.0 / 48.0 |
| Spirals | 22.0 | 53.3 | 56.7 / 53.3 |
| Cable photos | 39.3 | 39.3 | 41.3 / 44.7 |

**Varied training is needed for TraversalBench.** After the narrow training, the model solves Task 2 almost perfectly but gains nothing on TraversalBench. So the single drawing style was the main problem there.

**Varied training has a cost.** The narrow training is better on the two letter tests. No direct comparison with an interval was recorded.

## What stays hard

**Crossings.** The middle group gets the whole path right in 53% and 56% of the TraversalBench drawings without a crossing. With four or more crossings, it is at most 6%.

**Close lines, in two of three models.**

![Accuracy by gap after training](figures/gap.png)

**Figure 3: The figure of the poster.** Correct replies on Task 1 by gap, middle group trained, and the untrained Qwen3-VL-8B.

**Table 8: Correct replies by gap after training.** Percent, middle group.

| Gap (px) | 4 | 8 | 12 | 16 | 24 | 32 | 48 | 64 | 96 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-8B, run 1 | 64 | 68 | 65 | 64 | 61 | 66 | 68 | 69 | 63 |
| Qwen3-VL-8B, run 2 | 55 | 64 | 68 | 60 | 59 | 62 | 63 | 71 | 56 |
| InternVL3.5-8B | 39 | 47 | 65 | 70 | 83 | 84 | 83 | 82 | 81 |
| Gemma-4-E4B | 39 | 39 | 43 | 57 | 64 | 67 | 64 | 69 | 66 |
| Qwen3-VL-8B, untrained | 26 | 27 | 31 | 29 | 20 | 36 | 27 | 26 | 35 |

**InternVL and Gemma fail where the lines run close.** Below 16 px, they stay far below their scores at wide gaps. Qwen's errors after training do not depend clearly on the gap. We have not tested why.

**Errors remain.** On Task 1, 30 to 38% of the answers are still wrong in Qwen and InternVL, including 5 to 12% invalid replies. In Gemma it is 44 to 51%.

## Early or middle layers

**Neither group is better everywhere.** In Qwen3-VL-8B, the middle group is ahead on TraversalBench and the spirals. The early group is ahead on the letter tests, including Task 1 (70% against 62–65%). On the spirals, the early group works only in run 2, so that result is **not firm**.

**So the results do not show that the fix must sit in layers 12 to 19.** They show that training up to about layer 19 helps and training layers 24 to 31 does not. Layers 0 to 3, 20 to 23 and 32 to 35 were in no group.

**InternVL is not an independent test of the middle group.** We chose layers 12 to 19 partly because the untrained InternVL3.5-8B reads the line at about layers 13 to 19 (see [page 4](04-where-lost.md#which-tokens-carry-the-line)).

## A bias that remains

**The rule on D alone can be too generous.** The untrained InternVL3.5-8B passes the rule of +10 points on Task 1, with an interval from +13.6. However, its whole lead comes from the drawings where the answer is farther: +34.4 there, against +1.1 when it is nearer. So we report both halves for every model.

**Table 9: D in each half, Task 1.** In points.

| Model | Group | Answer farther | Answer nearer |
|---|---|---|---|
| Qwen3-VL-8B | Untrained | +18.5 | −5.4 |
| | Early, runs 1 / 2 | +71.2 / +75.2 | +57.8 / +53.1 |
| | Middle, runs 1 / 2 | +65.8 / +63.6 | +47.6 / +44.2 |
| | Late, runs 1 / 2 | +9.6 / +10.0 | −6.3 / −10.0 |
| InternVL3.5-8B | Untrained | +34.4 | +1.1 |
| | Early | +69.3 | +57.6 |
| | Middle | +78.0 | +56.0 |
| | Late | +29.8 | −2.0 |
| Gemma-4-E4B | Untrained | +12.2 | −14.1 |
| | Early | +46.2 | +26.5 |
| | Middle | +61.9 | +33.1 |
| | Late | +7.0 | −15.6 |

**The trained models still lean toward the farther letter.** In the early and middle groups, the lead is 12 to 22 points larger when the answer is farther (20 to 29 in Gemma). But they now lead in both halves, which the untrained models do not.

## What the results mean

- **The encoder delivers enough of the line in clean drawings.** It stayed frozen, and the models still learned to follow the line. So the untrained language model does not use what it receives.
- **The place matters.** Training early or middle layers works in all three models, and training late layers does not. Changing only the late layers comes too late.
- **It is not a general repair.** There is no firm gain on cable photos, and paths with many crossings stay hard. InternVL and Gemma were not tested on either.
- **Waking or teaching is open.** The training may wake an ability that the model had, or teach a new one. These runs cannot separate the two.
- **Related work.** *VLMs Trace Without Tracking* ([arXiv 2605.15672](https://arxiv.org/abs/2605.15672)) finds that line information already weakens inside Qwen3-VL-8B's encoder. Both can be true: the encoder may lose some of it, but enough is left for much better tracing in clean drawings.
- **What we do not claim.** That the fix works for VLMs in general, that it repairs line tracing in real images, that the encoder is perfect, or that the fix must sit in the middle layers.
