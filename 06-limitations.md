# 6. Limitations

[Back to the overview](README.md)

## Models

- **4-bit.** Qwen3-VL-32B, InternVL3.5-38B and Gemma-4-31B ran with their language models in 4-bit. A negative result for these models cannot be separated from the effect of the quantization.
- **Few families.** Most analyses cover Qwen3-VL. InternVL3.5 and Gemma 4 join only some tests. In the training study, the language models of Qwen3-VL-8B and InternVL3.5-8B both come from Qwen3, so Gemma-4-E4B is the only other family there.
- **Nothing looks inside Gemma.** The tools inside the language model fit Qwen and, in part, InternVL. So we do not know why Gemma-4-31B follows the line.

## Prompts and answer modes

- **One prompt wording.** Each test uses one wording, written for Qwen.
- **Answer modes differ between models.** Qwen3-VL-32B ignores the request for one letter, so it reasons. Qwen3-VL-8B answers directly. [Page 3](03-ruled-out.md#reasoning-direct-answers-and-reasoning) checks this for one image set, but direct answers and reasoning should not be compared across models.

## Drawings

- **Only two cues are balanced.** Task 1 balances the distance from S and the direction of the line end. Other cues, such as line length or the position in the drawing, are not balanced. The regression on [page 2](02-shortcuts.md) shows that some cue is still missing.
- **The balance works on average.** The two cues are always opposed in each drawing.
- **TraversalBench is redrawn.** Its drawing code is not public, so we drew it again. Our scores cannot be compared with published ones. We designed the varied training drawings with knowledge of the benchmark, but used none of its drawings or texts.

## Analyses

- **Exploratory analyses.** Everything inside the language model ([page 4](04-where-lost.md)) and the cue regression ([page 2](02-shortcuts.md)) were chosen after earlier results. Many layer groups were tested without a correction for multiple comparisons.
- **A probe shows information, not use.** A high probe score means that the information is in the hidden states, and not that the model uses it.
- **Peak depth.** The best depth of the next-dot probe was chosen on the test drawings, so the peak values are slightly high.
- **Later steps of Task 2 are not free replies.** They start from a correct list.
- **Noise between runs.** Most tests ran once. The intervals cover the choice of test drawings, not the choice of seeds or training runs.

## Training

- **Few runs.** Qwen3-VL-8B ran the training twice, InternVL3.5-8B and Gemma-4-E4B once. Gemma ran on the day of the results freeze.
- **Few layer groups.** Only three groups of eight layers per model were trained.
- **Middle layers were chosen with InternVL in mind.** So InternVL is not an independent test of that choice.
- **No encoder training for comparison.** Where training works does not prove what is broken.
- **No transfer to real photos.** There is no firm gain on cable photos, which only Qwen3-VL-8B saw.
- **Scaled drawings for InternVL.** It takes one image of 448 px, so its training drawings were scaled down. Compare each model with its own untrained version, not the models with each other.
