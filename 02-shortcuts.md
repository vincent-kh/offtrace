# 2. Shortcuts: four versions of the task

[Back to the overview](README.md)

1. [Why this page exists](#why-this-page-exists)
2. [The four versions](#the-four-versions)
3. [Version 1: the letter on S's side](#version-1-the-letter-on-ss-side)
4. [Version 2: the distance from S](#version-2-the-distance-from-s)
5. [Version 3: the direction of the line end](#version-3-the-direction-of-the-line-end)
6. [Version 4: both shortcuts balanced](#version-4-both-shortcuts-balanced)
7. [Signs that 32B reads the line in part](#signs-that-32b-reads-the-line-in-part)
8. [Decision rules](#decision-rules)
9. [What the results mean](#what-the-results-mean)

## Why this page exists

The poster shows Task 1 only in its final form. That form took four versions. Each time a model seemed to follow the line, we found a local shortcut in the drawings that gave the same answer. This is a result of its own: **line-tracing drawings are full of local shortcuts, and accuracy alone overstates what a model can do.**

## The four versions

**Table 1: The shortcut of each version and its fix.**

| Version | Shortcut found | Fix in the next version |
|---|---|---|
| 1 | The answer is the only letter on S's side | Put three letters on S's side |
| 2 | The answer is never the letter nearest to S | Add a matched decoy, as far from S as the answer within 15% |
| 3 | The line end at the answer points more toward S, and the answer is still slightly farther | Balance the two cues against each other |
| 4 | – | Tighten the distance match to 5% |

## Version 1: the letter on S's side

In the first drawings, the answer was the only letter on S's side. A model that picks the letter on S's side is always correct.

**Table 2: Accuracy by the number of letters on S's side.** Gaps of 16 to 64 px. The first row gives the score of the shortcut.

| | 1 letter on S's side | 3 letters on S's side |
|---|---|---|
| Side shortcut | 100% | 33% |
| Qwen3-VL-8B | 86% | 21% |
| Qwen2.5-VL-7B | 84% | 23% |

**The high scores came from the shortcut.** With three letters on S's side, both models fall below the shortcut's 33%.

## Version 2: the distance from S

With three letters on S's side, the models picked the letter nearest to S more often than chance. The answer was never the nearest letter, so this habit lowered their scores. Version 2 adds a *matched decoy*: a wrong letter on another line, about as far from S as the answer.

![A drawing with a matched decoy](figures/matched_decoy_example.png)

**Figure 1: A drawing of version 2.** The gap is 96 px. The answer is J, and the letter U is the matched decoy.

**Table 3: Accuracy and D on version 2.** 900 drawings. Bold marks the only model that prefers the answer.

| Model | Accuracy at 96 px | D, all gaps |
|---|---|---|
| Qwen3-VL-8B | 26% [18, 35] | −4.0 [−8.4, +0.4] |
| Qwen2.5-VL-7B | 28% [20, 37] | −7.7 [−12.3, −3.1] |
| **Qwen3-VL-32B, 4-bit, reasoning** | **72% [63, 81]** | **+27.8 [+22.8, +32.8]** |

**The small models do not follow the line.** Qwen3-VL-8B picks the answer about as often as the matched decoy, which is **not firm**. Qwen2.5-VL-7B even prefers the decoy, a **clear loss**.

**Qwen3-VL-32B seemed to follow the line.** It prefers the answer, a **clear gain**, and does better at wide gaps.

## Version 3: the direction of the line end

Version 2 still held two cues. The answer was slightly farther from S than the decoy, by 11.5 px on average. And the end of the correct line pointed more toward S than the end of the decoy line. **The direction of the line end alone separates the answer from the decoy in 84% of the drawings.**

The direction could not be matched exactly. The correct line must pass the stretch beside the neighbour line, so its end tends to point outward. At gaps of 64 and 96 px, fewer than 1% of the drawings come close to a match.

**The fix: balance the two cues.** In half of the drawings, the answer is farther from S, but the decoy's line end points more toward S. In the other half, both cues are reversed. So each cue alone is right only half of the time.

![One drawing from each half](figures/two_halves_example.png)

**Figure 2: One drawing from each half.** Left: the answer H is farther from S, but the line end at T points more toward S. Right: the answer W is nearer to S, and its line end points more toward S. The circles and captions are not in the real drawings.

## Version 4: both shortcuts balanced

Version 3 allowed a 15% difference in distance. Version 4 tightens it to 5%. Version 4 is Task 1 on the poster.

**Table 4: D before and after the balance.** In points, with 95% intervals over 900 drawings. Bold marks the two values that the rule judges. The column of version 2 uses the same reasoning prompt as versions 3 and 4, so 32B gets +26.0 here and +27.8 in Table 3. Intervals of the same run can differ by a few tenths between pages, because the bootstrap draws differ.

| Model and answer mode | Version 2 | Version 3, 15% match | Version 4, 5% match |
|---|---|---|---|
| Qwen3-VL-32B, reasoning | +26.0 [+20.9, +30.9] | **+13.4 [+8.3, +18.7]** | **+15.2 [+9.9, +20.3]** |
| Qwen3-VL-8B, direct | −4.0 [−8.3, +0.3] | +0.0 [−4.2, +4.6] | +7.4 [+2.7, +11.9] |
| Qwen3-VL-8B, reasoning | −1.4 [−5.3, +2.3] | −7.0 [−10.8, −3.2] | not run |

**32B keeps about half of its lead.** Both values are a **clear gain** over the decoy. However, the rule asks for an interval above +10 points, and both intervals include +10. So both decisions are **inconclusive**.

**A close call.** On version 4, the lower limit is just below +10. A second draw of the bootstrap gives a lower limit of +10.3. We keep the decision of the first interval, because the rule names it. The safe reading is that the result lies on the border.

**8B.** With direct answers, 8B shows a small **clear gain** on version 4. Earlier versions showed no sign that 8B follows the line, so this gain probably comes from a cue that the drawings still hold. With reasoning, 8B prefers the decoy, a **clear loss**, and 27.9% of its replies are invalid.

## Signs that 32B reads the line in part

**D grows with the gap.** The local cues do not get stronger with the gap, so they cannot easily explain a rise. A model that reads the line should show one, because two close lines are hard to tell apart. 8B shows no such rise.

**Table 5: D of 32B by gap.** In points, with 100 drawings in each cell. No interval was recorded for single gaps.

| Gap (px) | 4 | 8 | 12 | 16 | 24 | 32 | 48 | 64 | 96 |
|---|---|---|---|---|---|---|---|---|---|
| Version 3 | +1 | −3 | +8 | +12 | +16 | +18 | +20 | +27 | +22 |
| Version 4 | −5 | +10 | +8 | +9 | +16 | +36 | +21 | +15 | +27 |

**Both models still use a cue.** Each one prefers the answer more when the answer is the farther letter.

**Table 6: D in each half.** In points, with 95% intervals where they were recorded.

| Model and version | Answer farther from S | Answer nearer to S |
|---|---|---|
| 32B, version 3 | +18.8 [+12.0, +25.9] | +8.3 [+0.9, +15.5] |
| 32B, version 4 | +24.4 [+17.4, +31.6] | +5.7 [−1.6, +12.9] |
| 8B direct, version 3 | +8.8 [+2.5, +14.5] | −8.5 [−14.6, −2.8] |
| 8B direct, version 4 | +19.6 | −5.2 |

**8B's zero hides a habit.** On version 3, its two halves cancel. Its average near zero comes from a habit that the balance cancels, and not from random picks.

**Preference at equal cues.** A logistic regression predicts the pick from the two cue differences and from the gap. It then estimates the share of answer picks for a drawing where both cues are equal. This analysis was planned after the results above, so it has no decision rule.

**Table 7: Share of answer picks at equal cues.** Only the replies that pick the answer or the decoy, from versions 3 and 4 together. Estimates with 95% intervals. Bold marks the main value.

| Model and answer mode | Replies | Gap below 24 px | Gap of 24 px or more |
|---|---|---|---|
| Qwen3-VL-32B, reasoning | 1,122 | 56% [50, 61] | **66% [62, 69]** |
| Qwen3-VL-8B, direct | 835 | 62% [56, 68] | 56% [51, 60] |
| Qwen3-VL-8B, reasoning | 329 | 43% [34, 53] | 40% [33, 47] |

**Table 8: Pull of each cue.** Regression weights for one standard deviation of the difference between the answer and the decoy. A negative direction weight means that the model prefers the line end that points *less* toward S. Bold marks the strongest pull.

| Model and answer mode | Line-end direction | Distance from S |
|---|---|---|
| Qwen3-VL-32B, reasoning | −0.08 [−0.25, +0.07] | +0.18 [+0.02, +0.34] |
| Qwen3-VL-8B, direct | **−0.73 [−0.94, −0.53]** | −0.25 [−0.44, −0.07] |
| Qwen3-VL-8B, reasoning | −0.21 [−0.56, +0.12] | +0.10 [−0.15, +0.36] |

**At wide gaps, 32B prefers the answer even when the cues are equal.** This is a **clear gain** over 50%, and it is about 10 points above 8B. At small gaps, 32B is no better than 8B.

**8B follows the line-end direction.** 32B hardly uses it, and leans only a little toward the farther letter.

**The baseline is not 50%.** 8B also picks the answer more often at equal cues, although it does not seem to follow the line. So some cue is still missing from the regression, such as the position in the drawing. Compare 32B with 8B, and not with 50%.

## Decision rules

Every test with a verdict had its decision rule written down before the run, in a dated change log. Analyses without such a rule are marked as exploratory on these pages. The rule for versions 3 and 4 is:

- **Follows the line without the shortcuts:** the lower limit of the 95% interval of D is above +10 points.
- **The shortcuts explain it:** the upper limit is below +10 points.
- **Inconclusive:** otherwise.

## What the results mean

- **About half of the lead of 32B came from shortcuts.** Its D fell from +26 on version 2 to +13–15 on versions 3 and 4.
- **The rest looks like reading the line.** It grows with the gap, and at wide gaps it stays when the cues are equal. [Page 4](04-where-lost.md) finds where 32B reads the line.
- **8B follows local shape, not the line.**
- **Lesson for line-tracing tests.** Report D in both halves of the drawings and by gap, and not only accuracy. A rule on D alone can pass a model that uses a cue, as the untrained InternVL3.5-8B shows on [page 5](05-lora-fix.md#a-bias-that-remains).
- **Limits.** 32B ran in 4-bit, and each model has one prompt wording. The balance works only on average, because the two cues are always opposed. Other cues, such as line length, are not balanced.
