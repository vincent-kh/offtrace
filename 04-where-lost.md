# 4. Inside the language model

[Back to the overview](README.md)

[Page 3](03-ruled-out.md) leaves the language model as the only suspect. This page looks inside it, first on Task 2 and then on Task 1. All analyses on this page are exploratory: no decision rule was fixed before the runs.

1. [Method on Task 2](#method-on-task-2)
2. [The signal by depth](#the-signal-by-depth)
3. [A caveat: correct picks](#a-caveat-correct-picks)
4. [Is the line overruled, or weak all along?](#is-the-line-overruled-or-weak-all-along)
5. [Which tokens carry the line](#which-tokens-carry-the-line)
6. [The line as a path](#the-line-as-a-path)
7. [Probe against model, four models](#probe-against-model-four-models)
8. [Where 32B reads the line on Task 1](#where-32b-reads-the-line-on-task-1)
9. [What the results mean](#what-the-results-mean)

## Method on Task 2

Task 1 shows that the models fail, but it gives only one choice per drawing. On Task 2, each drawing gives up to seven choices between the curve and the distance.

![A drawing of Task 2 in four versions](figures/edited_versions.png)

**Figure 1: A drawing of Task 2 and three edited versions.** *No line* shows what the dot positions alone give. *Cut line* misses 36 px between S and the first dot, inside the orange circle. *Line kept near the dots* keeps only the line close to each dot. The circle is not in the real drawing.

**Models.** Qwen3-VL-8B and InternVL3.5-8B in 16-bit, and Qwen3-VL-32B and InternVL3.5-38B in 4-bit. The language models of the two families have the same depth, but the vision encoders differ.

**One pass, seven choices.** The correct list is already written into the reply. Then one pass shows, before each colour, how the model scores all the remaining dots. So an early mistake cannot disturb the later steps.

**Tools.**

- **Logit lens:** apply the model's output head to every layer, and not only the last one. It shows which dot each layer prefers.
- **Blocked attention:** stop the language model from reading some image tokens.
- **Token swap:** give the language model some tokens of the original drawing, and take the rest from the no-line drawing.
- **Next-dot probe:** a small classifier that finds the next dot from the hidden states at two dots. It is trained on one seed of drawings and tested on another.

## The signal by depth

![Next-dot probe by depth in the poster](figures/depth.png)

**Figure 2: The figure of the poster.** Qwen3-VL-8B. The probe on the drawing with the line, the probe on the drawing without it, and the model's own answer.

![Next-dot probe by depth, both Qwen models](figures/probe_by_depth.png)

**Figure 3: The probe by depth in both Qwen models.** *Only the dots* and *all but the dots* mix the original and the no-line drawing: only the named tokens come from the original.

**Table 1: Next over nearest of the probe by depth.** The 634 steps where the next dot is not the nearest. The intervals are about ±4 points. Bold marks the peak.

| Model and layers passed | Original | No line | Only the dots from the original | All but the dots from the original |
|---|---|---|---|---|
| 8B, input | 68% | 47% | 65% | 55% |
| **8B, 19 of 36** | **77%** | 50% | 53% | 63% |
| 8B, last | 52% | 47% | 47% | 48% |
| 32B, input | 71% | 43% | 66% | 54% |
| **32B, 48 of 64** | **80%** | 46% | 46% | 67% |
| 32B, last | 60% | 51% | 51% | 57% |

**The model's own answer** is 35% in 8B and 55% in 32B.

**The signal grows before it fades.** It is strongest in the middle layers and much weaker at the end. Without the line, the probe stays near 50%, so the signal comes from the line.

**Its source changes.** At the input, the signal is the one that the encoder wrote into the dot tokens. At the peak, it comes from the line and the background instead. So the language model seems to build a second signal at the dots, and the first one fades.

**The answer follows this signal only weakly.** At the peak, the probe often prefers the next dot while the model prefers the nearest one. This happens at 61% of such steps in 8B and 42% in 32B.

**A stronger line helps only a little.** If the part of every token that the line adds is doubled, next over nearest rises by 8 points in 8B and 4 points in 32B.

## A caveat: correct picks

*Next over nearest* uses only the steps where the nearest dot is wrong. However, the nearest dot is correct at 55% of all steps. A model that avoids the nearest dot looks good on this measure, but it does not name more dots correctly. *Correct picks* use all 1,400 steps.

**Table 2: Correct picks.** 200 drawings, all steps. The gain from the line is in points. The probe is the one of Table 1 at its best depth. Bold marks the best model.

| Model | With the line | Without the line | Gain from the line, all steps / first step | Probe |
|---|---|---|---|---|
| Qwen3-VL-8B | 60% | 51% | 8.5 / 9.0 | 72% |
| Qwen3-VL-32B | 70% | 52% | 18.9 / 10.5 | 76% |
| InternVL3.5-8B | 72% | 49% | 22.5 / 22.0 | – |
| **InternVL3.5-38B** | **80%** | 45% | **34.9 / 24.0** | – |

**The unused signal is smaller than it looks on the poster.** The gap between the probe and the model is 13 points in 8B (72% vs 60%) and 6 points in 32B. On next over nearest it was 42 and 26 points. At the first step the gap stays larger, with 17 and 13 points.

**The line adds little in Qwen3-VL-8B.** Most of its correct picks need only the dot positions. InternVL gains two to four times as much from the line. No intervals were recorded for these gains.

## Is the line overruled, or weak all along?

Perhaps an earlier layer reads the line well, and later layers overrule it. Or perhaps the line is weak all along. The logit lens reads the position just before each colour.

**Table 3: Preference for the next dot at the last layer.** 200 drawings, all steps. The decoy here is a wrong dot about as far away as the next dot, so *next over decoy* of 50% means no preference. Brackets give 95% intervals. Bold marks the best model.

| Model | Next over nearest | Next over decoy, with / without the line | Is the line overruled? |
|---|---|---|---|
| Qwen3-VL-8B | 35% [31, 38] | 67% / 54% | Unclear |
| Qwen3-VL-32B | 55% [51, 59] | 76% / 58% | No |
| InternVL3.5-8B | 54% [51, 58] | 78% / 56% | Yes |
| **InternVL3.5-38B** | **74% [71, 78]** | 85% / 52% | No |

**The line is weak, not overruled.** In the two large models, no earlier layer prefers the next dot more than the last layer does. The rule: one seed picks the best earlier layer, and another seed tests if it beats the last layer by more than 5 points.

**One exception.** In InternVL3.5-8B, next over nearest falls from 60% at layer 25 to 55% at the end, a **clear loss** with an interval of [1, 11] points. Its line signal still grows after layer 25. The pull of the nearest dot only grows faster.

**This reads the answer position only.** The probe of Table 1 reads the dots instead, and there the signal is stronger.

## Which tokens carry the line

**Table 4: Share of the line's effect that blocked attention removes.** The language model cannot read any token on the line, in any layer. The first column uses the lead over the decoy, and the second the lead over the nearest dot. Brackets give 95% intervals.

| Model | Lead over the decoy | Lead over the nearest dot |
|---|---|---|
| Qwen3-VL-8B | −2% [−10, 5] | 4% [−4, 12] |
| Qwen3-VL-32B | 9% [4, 14] | 16% [12, 20] |
| InternVL3.5-8B | 36% [27, 46] | 47% [41, 55] |
| InternVL3.5-38B | 34% [28, 41] | 46% [41, 52] |

**Qwen does not need the tokens on the line.** In 8B the loss is **not firm**, and in 32B most of the effect stays. InternVL reads the line tokens directly, and loses a third to a half of the effect without them.

**InternVL3.5-8B reads the line in its middle layers.** Blocking these reads in layers 12 to 23 only removes 29% [22, 37] of the gain from the line in correct picks. The same block in Qwen3-VL-8B removes 0% [−11, 10].

**Attention is not proof of use.** All four models attend along the line that leaves the current dot. But blocking only these heads or layers removes almost nothing.

**Table 5: Share of the line's effect that each token group carries.** Only the named tokens come from the original drawing. Each cell gives the lead over the decoy / the lead over the nearest dot. A token is 32 px wide. Bold marks the main finding.

| Tokens from the original drawing | Qwen3-VL-32B | Qwen3-VL-8B |
|---|---|---|
| The eight dots | 7% / 4% | −1% / 0% |
| The line | 31% / 33% | 16% / 59% |
| **Blank tokens that touch the line or a mark** | **42% / 40%** | **59% / 59%** |
| Other blank tokens | 0% / −1% | 6% / −1% |

**Blank tokens next to the line carry the most.** They hold almost no ink, so the vision encoder must have written the line into them. The line spreads about one token wide. This is why blocking only the line tokens does little harm in Qwen. Two team members wrote this test independently, and their results agree.

**A single line token shows a piece, not the path.** In both 8B models, a linear probe on one line token finds the orientation of the line almost always. It cannot tell which way leads to E. So the language model must join the pieces.

## The line as a path

**Table 6: Share of the line's effect at the first step that a cut removes.** The lead over the decoy, 95 steps. Both cuts remove 36 px of line. The *S-to-dot-1 cut* lies on the path that the first step needs. The *later cut* lies between two later dots, usually dots 4 and 5. The last column is the loss in the line's effect for each radian that the line turns. Brackets give 95% intervals.

| Model | S-to-dot-1 cut | Later cut | Loss per radian |
|---|---|---|---|
| Qwen3-VL-8B | 76% [35, 207] | 1% | 0.63 [0.29, 0.98] |
| Qwen3-VL-32B | 60% [43, 87] | −3% | 0.61 [0.28, 0.93] |
| InternVL3.5-8B | 68% [48, 99] | −3% | 0.55 [0.17, 0.96] |
| InternVL3.5-38B | 28% [17, 41] | −1% | 0.33 [0.05, 0.61] |

**A short cut does large harm.** The S-to-dot-1 cut is a **clear loss** in every model, and the later cut is not. So the models use the connection from S to the first dot, and not only the ink near S.

**Bends weaken the line.** The line's effect falls in every model when the line turns more. So the line helps least where tracing is needed most. Turning explains only a small part of the differences between steps.

## Probe against model, four models

**Table 7: Next-dot probe at the input of the language model, against the model itself.** Next over nearest on the 634 steps. The last column is the gain over a probe on no-line drawings. Brackets give 95% intervals, where they were recorded.

| Model | Model itself | Probe | Part of the probe due to the line |
|---|---|---|---|
| Qwen3-VL-8B | 35% | 69% [65, 72] | 22 points [17, 26] |
| Qwen3-VL-32B | 55% | 74% [70, 78] | 30 points [26, 34] |
| InternVL3.5-8B | 54% | 63% | 18 points |
| InternVL3.5-38B | 74% | 70% | 29 points |

**Qwen leaves information unused.** The dot tokens hold a much better signal than Qwen's own choice. InternVL3.5-38B is the only model that does not stay below its probe.

**InternVL3.5-38B follows the line best.** It is the only model that passes the tracing rule on Task 2, with a correct streak of 2.56 [2.12, 3.02].

## Where 32B reads the line on Task 1

On Task 1, Qwen3-VL-8B is at chance, so the analyses inside the model look at 32B. They use the drawings of version 2 (see [page 2](02-shortcuts.md)), and one test is repeated on version 4.

**Measure.** The reply starts with "Final answer:", so the next token is the letter. The model is correct if it scores the answer above the matched decoy. This *two-way accuracy* is 50% by chance. On 60 drawings at gaps of 48 to 96 px, 32B gets 78% and 8B 42%.

**Swapped drawings.** Each drawing has two edited versions, in which letters change places but the lines stay the same.

![An original drawing and its two swapped versions](figures/image_pair_example.png)

**Figure 4: An original drawing and its two changed versions.** Middle: S and W swap, so the answer becomes K. Right: J and C swap, so the answer becomes C.

**Patching: where the answer is stored.** We copy the hidden states of some positions from the original into the swapped drawing, in layers 0 to 30, and measure how much of the original answer comes back. Copying the answer letter brings back 0.84 of it, and copying the line from S brings back 0.00. So the model keeps "which letter is where" at the letters. However, the line is the same in both drawings of a pair, so patching cannot show if the model reads it. That is why we also block attention.

**Table 8: Label probe.** Tells the answer from the matched decoy, from the hidden states at the two letters. Trained on 450 drawings and tested on 450 others. Chance is 50%. The last column uses no model, only five numbers about the shape near each letter.

| Model | Input of the language model | Best layer | Shape near the letters only |
|---|---|---|---|
| Qwen3-VL-8B | 68% [63, 72] | 85% (layer 18 of 36) | 86% [83, 89] |
| **Qwen3-VL-32B** | 72% [68, 76] | **94%** (layers 48–52 of 64) | 86% [83, 89] |

**The two models start alike.** At the input, neither beats the local shape. So 32B does not start with a better image.

**32B gains late.** Only 32B rises above the local shape, in layers 44 to 52. No interval was recorded for the best layers.

**Table 9: Loss of two-way accuracy when the line is blocked in layers 44 to 51.** 32B, 210 pairs per set, in points. Each row is paired with the line open to all positions. Brackets give 95% intervals. Bold marks the main result.

| Positions that cannot read the line | Version 2 | Version 4 |
|---|---|---|
| All positions | 17 [11, 24] | 10 [4, 18] |
| **Text positions only** | **17 [10, 23]** | **10 [3, 17]** |
| Image tokens only | 4 [0, 9] | 4 [−1, 8] |
| The letters and S only | −1 | 1 |

**The text reads the line directly.** The text positions are the question and the start of the reply. Blocking them alone costs as much as blocking every position. Blocking the letters costs nothing. So the line information does not reach the answer through the letters.

**Not a result of the shortcut.** Version 4 balances the two shortcuts, and the loss is still there. It is smaller, which fits the lower accuracy of 32B on version 4.

**Only a part of the answer.** If every other image token stays readable, blocking the line alone lowers the accuracy only from 78% to 73%. Again, the encoder has spread the line into the blank tokens.

**When 32B reads the image.** Blocking all image tokens in layers 0 to 19 barely changes the accuracy (0.77 to 0.72), so the image is read later, in about layers 20 to 55. Keeping the line open helps only in layers 44 to 51, by 17 points [11, 24].

## What the results mean

- **The line reaches the language model.** At its input, a probe on the dot tokens finds the next dot far more often than the model.
- **It grows, then fades.** The signal at the dots is strongest in the middle layers (layer 19 of 36 in 8B, 48 of 64 in 32B) and weak at the end.
- **The answer uses only a part of it.** The gap is large on next over nearest and smaller, but still there, on correct picks.
- **The encoder spreads the line.** It writes the line into the blank tokens beside it, about one token wide.
- **32B reads the line in a narrow band.** In layers 44 to 51, its text positions read the line tokens directly. Its lead over the decoy appears only at wide gaps (see [page 2](02-shortcuts.md)).
- **InternVL uses the line more than Qwen.** It reads the line tokens in its middle layers. We do not know why Qwen3-VL-8B does not.
- **A corrected claim.** Our first summary said that the encoder writes the line's vote into the dot tokens. The token swap showed that this is wrong for Qwen: the dot tokens hold the signal, but the model does not take it from there.
- **Limits.** All analyses were chosen after seeing earlier results, and many layer groups were tested without a correction for multiple comparisons. Later steps on Task 2 start from a correct list, so they are not free replies. The large models ran in 4-bit. The peak depth of Table 1 was chosen on the test drawings, so its values are slightly high. Table 1 covers Qwen only.
