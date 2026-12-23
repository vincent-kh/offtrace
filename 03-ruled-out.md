# 3. Ruled-out stages

[Back to the overview](README.md)

A VLM passes the drawing through a vision encoder and then a language model, which writes the answer. The poster tests each stage in one line. This page gives the evidence and the limits of each test.

1. [Resolution: larger photos of cables](#resolution-larger-photos-of-cables)
2. [Zoom: a model trained to use a zoom tool](#zoom-a-model-trained-to-use-a-zoom-tool)
3. [Token grid: lines further apart in tokens](#token-grid-lines-further-apart-in-tokens)
4. [Encoder: two encoders compared](#encoder-two-encoders-compared)
5. [Reasoning: direct answers and reasoning](#reasoning-direct-answers-and-reasoning)
6. [What the results mean](#what-the-results-mean)

**Table 1: Summary of the tests.**

| Stage | Test | Result | Verdict |
|---|---|---|---|
| Drawing | Real cable photos at twice the size | +0.7 points [−3.0, +4.1] | No gain |
| Drawing | Forced zoom | 22% to 29% correct, but mostly from the instruction | Small effect |
| Vision encoder | Lines one to four tokens apart | No gain | Ruled out |
| Vision encoder | Two lines in one token after the 2×2 merge | 6 to 8 points lost | Small effect |
| Vision encoder | Another encoder with the same language model | 39% vs 35% correct | Ruled out |
| Answer | Step-by-step reasoning | 8B: D −1.4 [−5.3, +2.3] | Ruled out |

## Resolution: larger photos of cables

If the models cannot see the lines well enough, a larger image should help.

**Data.** Real photos of cables from the RealNLR set. Each item is one photo with a start point R and a few lettered points, and the model names the letter on the cable of R. There are 920 items from 175 photos. Each photo is shown at 1×, 1.5× and 2× its size. Chance is 31.6%, because most items have three or four letters.

**Models.** Qwen3-VL-32B in 4-bit reasons before it answers. It is the main model, because it was the only one that followed the line in part on drawings. Qwen3-VL-8B answers with one letter.

**Decision rule.** Fixed before any result was seen: there is *no gain* if the whole interval of the 2× minus 1× difference lies within ±7.5 points.

**Table 2: Accuracy by image size.** Percent, with 95% intervals over photos, because items from the same photo are not independent.

| Model | 1× | 1.5× | 2× | 2× minus 1×, in points |
|---|---|---|---|---|
| **Qwen3-VL-32B** | 36.8 [33.3, 40.5] | 37.3 [33.5, 40.9] | 37.5 [33.4, 41.5] | **+0.7 [−3.0, +4.1]** |
| Qwen3-VL-8B | 35.2 [31.2, 39.6] | 33.7 [29.9, 37.6] | 34.8 [30.5, 39.2] | −0.4 [−3.5, +2.8] |

**No gain.** Both models stay about 5 points above chance at every size.

**Close cables.** Items are harder when the cables run close together. Upscaling does not measurably reduce this difficulty for 32B.

**Limit.** Cables that cross still touch at any size, and 89% of the items keep some contact at 2×. So this test could recover only a part of the errors, and it recovered none that we can measure.

## Zoom: a model trained to use a zoom tool

A larger whole image did not help. Here the model chooses what to enlarge, on the drawings of Task 1.

**Models.** *Pixel-Reasoner* is Qwen2.5-VL-7B after extra training to zoom while it reasons (`TIGER-Lab/PixelReasoner-RL-v1`). The *base model* is Qwen2.5-VL-7B. Both run in 16-bit and reason before they answer.

**Tool.** The model writes a box and gets this part of the drawing back as a new image, with a border of 10% of the drawing on each side. It can call the tool up to six times.

![The enlarged view](figures/zoom_example.png)

**Figure 1: The enlarged view.** The box marks the *closest place*, where the line from S runs next to the neighbour line. The orange box is not in the real drawing.

**Conditions.**

- **Tool offered:** Pixel-Reasoner may use the tool.
- **Instruction only:** the prompt says to zoom first into the closest place, but there is no tool.
- **Fake zoom:** the same instruction and a tool, but each call returns the whole original drawing.
- **Forced zoom:** the same instruction and the real tool.
- **Enlarged view:** no tool, but the closest place is given as a second image.

**Table 3: All conditions.** 900 drawings of Task 1. D is in points with 95% intervals. A dash means that the value was not recorded. Bold marks the largest D.

| Condition | Accuracy | Decoy picks | D |
|---|---|---|---|
| Base model | 26% | 23% | +2.8 [−1.8, +7.2] |
| Pixel-Reasoner, tool offered | 22% | 22% | −0.6 [−4.9, +3.9] |
| Pixel-Reasoner, instruction only | 27% | – | +6.9 [+2.4, +11.2] |
| Pixel-Reasoner, fake zoom | 26% | – | +10.8 [+6.6, +14.9] |
| **Pixel-Reasoner, forced zoom** | **29%** | **13%** | **+16.0 [+12.0, +20.1]** |
| Pixel-Reasoner, enlarged view | 25% | 20% | +4.6 [+0.2, +8.7] |
| Base model, enlarged view | 27% | 18% | +8.9 [+4.6, +13.3] |

**The model rarely zooms on its own.** It calls the tool in only 5% of the drawings. Its boxes then cover 13% of the closest place on average.

**The zoom training gives no gain.** With the tool offered, Pixel-Reasoner is 3.3 points [−8.0, +0.9] below its base model, which is **not firm**.

**Table 4: Parts of the gain from the forced zoom.** Gain in D over *tool offered*, paired by drawing, in points with 95% intervals.

| Condition | Gain | What it adds to the row above |
|---|---|---|
| Instruction only | +7.4 [+2.9, +12.0] | The instruction |
| Fake zoom | +11.3 [+6.4, +16.2] | A tool call and a second look at the drawing |
| Forced zoom | +16.6 [+12.0, +21.1] | The enlarged pixels |

**More than half of the gain needs no zoom.** The instruction alone gives about 7 points, and the second look adds about 4. The enlarged pixels add 5.2 points [+1.8, +8.9] over the fake zoom, which is a **clear gain** but a small one.

**The gain does not look like tracing.** A model that follows the line should do better at wide gaps. The D of the forced zoom is between +11 and +25 at every gap, and already +16 at 4 px.

**The forced crops miss the closest place.** The requested box covers 19% of it on average, and at least half of it in only 9% of the drawings.

**The enlarged view helps a little.** It raises D by 5.1 points [+0.6, +9.7] in Pixel-Reasoner and 6.1 [+1.6, +10.8] in the base model. Accuracy rises by only 1 to 3 points, so most of the gain comes from fewer decoy picks. The second image also tells the model where to look, so the larger pixels may not be the cause.

**Lesson.** An instruction or a second look can raise D by about 11 points. New prompts need a control such as the fake zoom.

## Token grid: lines further apart in tokens

This was the first idea of the project: two close lines fall into the same image token, and the language model cannot tell them apart.

**Lines further apart.** The drawings of Task 2 were drawn at five sizes, so that neighbouring parts of the curve are 1, 1.5, 2, 3 or 4 tokens apart. The measure is the correct streak.

**Table 5: Correct streak by size.** Mean over 200 drawings, with the colours named in the prompt. The first row gives the distance between neighbouring parts of the curve, in tokens.

| Model and answer mode | 0.5× | 0.75× | 1× | 1.5× | 2× |
|---|---|---|---|---|---|
| *Distance in tokens* | 1 | 1.5 | 2 | 3 | 4 |
| Qwen3-VL-8B, direct | 0.73 | 0.64 | 0.47 | 0.48 | 0.38 |
| Qwen3-VL-8B, reasoning | 1.04 | 0.95 | 0.99 | 0.84 | 0.81 |
| Qwen3-VL-32B, direct | 0.99 | 1.28 | 1.04 | 1.00 | 0.91 |
| Qwen3-VL-32B, reasoning | 1.11 | 1.94 | 1.32 | 1.56 | 1.43 |

**Wider spacing does not help.** From 0.5× to 1×, the paired gain is −0.26 [−0.44, −0.07] for 8B with direct answers, a **clear loss**. The other three gains are **not firm**, the largest being +0.20 [−0.12, +0.53].

**The 2×2 merge.** The Qwen encoder turns each 2×2 group of 16 px patches into one 32 px token. We drew pairs of lines at two small shifts: at one shift both lines fall into the same token, and at the other into different tokens. A linear probe then tells the line from S apart from its neighbour, before and after the merge.

**Table 6: Change through the merge.** Balanced accuracy of the probe, at a gap of half a token. The last column is the extra loss when the two lines share a token, with 95% paired intervals.

| Encoder | Shared token, before → after | Separate tokens, before → after | Extra loss when shared |
|---|---|---|---|
| Qwen3-VL-8B | 0.68 → 0.62 | 0.63 → 0.64 | −7.8 [−12.4, −3.0] |
| Qwen3-VL-32B | 0.73 → 0.67 | 0.63 → 0.63 | −6.3 [−11.3, −1.0] |
| Qwen3-VL-30B-A3B | 0.71 → 0.68 | 0.62 → 0.63 | −4.4 [−8.9, +0.3] |

**A real but small effect.** Sharing a token costs 6 to 8 points, and it is the same in both models. It does not explain the failure.

## Encoder: two encoders compared

Could 32B do better than 8B because of a better encoder? The encoders of Qwen3-VL-8B, 32B and 30B-A3B have the same architecture, with 27 blocks, and differ only in weights. 30B-A3B serves as a reference for a clear difference.

**Table 7: Similarity of two encoders on line patches.** Linear CKA, where 1 means the same representation up to rotation and scale, and 0 means unrelated ones.

| Pair | Block 8 | Block 16 | Block 24 | Block 26 | After the merge |
|---|---|---|---|---|---|
| **8B and 32B** | 0.97 | 0.87 | 0.79 | 0.13 | 0.57 |
| 8B and 30B-A3B | 0.96 | 0.90 | 0.82 | 0.30 | 0.80 |

**The encoders of 8B and 32B are nearly alike up to block 24.** Their weights also have a cosine similarity above 0.96.

**All encoders see the lines.** A probe separates line patches from background patches with an accuracy of 1.00 in every block, at every gap.

**A result that failed its control.** A probe separated patches of the correct line from patches of the decoy line with an accuracy above 0.9. At first this looked like tracing. However, the same probe also labels the *neighbour* line as the correct line:

**Table 8: Share of patches that the probe labels as the correct line.** Block 16. A probe that reads "connected to S" would give a low value for the neighbour line.

| Encoder | Correct line | Neighbour line | Decoy line |
|---|---|---|---|
| 8B | 0.91 | **0.89** | 0.08 |
| 32B | 0.94 | **0.91** | 0.07 |
| 30B-A3B | 0.89 | **0.90** | 0.09 |

So the probe reads "this patch lies on one of the two long lines", and not "this line is connected to S".

Beyond the stretch where the two long lines run side by side, a probe on the encoder does tell the correct line from the neighbour line, with 0.89 to 0.92. However, a probe that gets only the patch position and S's side, without any encoder, does better still, with 0.99. So this is no sign of tracing either.

**Another encoder with the same language model.** InternVL3.5-38B uses the InternViT-6B encoder and a language model from the Qwen3-32B family. On Task 1 it scores 35% with D = +14.4, against 39% and +15.2 for Qwen3-VL-32B. Another encoder gives nearly the same result.

**Encoders and language models together.** D with reasoning. A dash means that no such model was tested.

**Table 9: D by encoder and language model.**

| Encoder | Qwen3 | GPT-OSS-20B | Gemma |
|---|---|---|---|
| Qwen | +15.2 | – | – |
| InternViT | +14.4 | −2.0 | – |
| Gemma | – | – | +56.0 |

**The grid cannot name the cause of Gemma's success.** Gemma differs in the encoder, the language model and the training at the same time. GPT-OSS-20B has only about 4B active parameters, so it may just be a weaker model.

## Reasoning: direct answers and reasoning

32B reasons before it answers, because it ignores the request for one letter. 8B answers directly. Could reasoning explain why 32B does better? We ran 8B with the same reasoning prompt, on the 900 drawings of version 2 (see [page 2](02-shortcuts.md)).

**Table 10: Accuracy and D by answer mode.** Accuracy at a gap of 96 px, where chance is 20%. D over all 900 drawings, in points with 95% intervals. Bold marks the row that the rule judges.

| Model and answer mode | Accuracy at 96 px | D | Invalid replies |
|---|---|---|---|
| Qwen3-VL-8B, direct | 26% [18, 35] | −4.0 [−8.3, +0.3] | 1.9% |
| **Qwen3-VL-8B, reasoning** | **31% [22, 40]** | **−1.4 [−5.3, +2.3]** | **35.3%** |
| Qwen3-VL-32B in 4-bit, reasoning | 71% [62, 80] | +26.0 [+20.9, +30.9] | 0.1% |

**With reasoning, 8B still does not follow the line.** Its interval lies below +10 points, so the rule says so. The gap between the models stays when the answer mode is the same. Counting the invalid replies as no pick gives −2.0 [−5.3, +1.6], so they do not change this.

**Reasoning adds a new error.** 8B now jumps to the end of the neighbour line in 14–22% of the replies, against 0–6% with direct answers.

**Table 11: Correct streak on Task 2.** Mean over 200 drawings, without the colour names. The best shortcut, which sorts the dots by their angle around S and never looks at the curve, gets 1.32.

| Model | Direct | Reasoning |
|---|---|---|
| Qwen3-VL-8B | 0.83 [0.64, 1.07] | 0.82 [0.63, 1.03] |
| Qwen3-VL-32B | 1.24 [0.95, 1.53] | 1.53 [1.20, 1.90] |

**Neither model follows even one line.** 8B stays below the shortcut in every run, a **clear loss**. The gain of 32B over the shortcut is **not firm**. Reasoning raises 32B a little, and most invalid replies with reasoning reach the token limit before the final list.

## What the results mean

- **The image is not the main limit.** A larger image, a forced zoom and an enlarged view each help by only a few points, and not in the way that tracing would.
- **The token grid has a small effect.** It does not cause the failure.
- **The encoders are not the source of the gap between 8B and 32B.** They are nearly alike, and another encoder with the same language model gives the same result.
- **Reasoning does not close the gap.**
- **So the language model is the only stage left.** [Page 4](04-where-lost.md) looks inside it.
- **Limits.** A linear probe shows that information exists, and not that the model uses it. The zoom study covers one model family of 7B. Each test uses one prompt wording.
