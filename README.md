# Where Do VLMs Lose the Line?

**Locating and fixing line-tracing failure in vision-language models**

Chih-Jui Wu, Chi-Lei Tsai, I-Hsien Chuang, Pin-Hao Chen, Tzu-Yi Wang · National Taiwan University · Multimodal AI, Fall 2026

[Project page](https://vincent-kh.github.io/offtrace/)

This repository holds the results that did not fit on the poster. The poster makes one claim: **the line is lost after the middle layers of the language model.** The pages below give the full numbers, the controls and the limits behind each part of it.

## Where to find each claim of the poster

**Table 1: The claims of the poster and the pages that support them.**

| Poster column | Claim on the poster | Details |
|---|---|---|
| Background | Following a line is easy for people. Most VLMs fail at it. | [1. Background](01-background.md), [2. Shortcuts](02-shortcuts.md) |
| Question and Method | Where is it lost? Test each stage. | [3. Ruled-out stages](03-ruled-out.md) |
| The Experiment | The line is lost after the middle layers of the language model. | [4. Inside the language model](04-where-lost.md) |
| The Check | If the loss is there, training before it should help. It does. | [5. The LoRA fix](05-lora-fix.md) |
| – | – | [6. Limitations](06-limitations.md), [7. Setup](07-setup.md) |

## In short

1. **The test needs care.** Line-tracing drawings are full of local shortcuts. We rebuilt the task four times before most of them were gone. After that, most models fall close to chance. See [page 2](02-shortcuts.md).
2. **The vision side is not the main cause.** A larger image, a zoom tool, the image-token grid, another vision encoder and step-by-step reasoning each leave the failure nearly unchanged. See [page 3](03-ruled-out.md).
3. **The language model receives the line but does not use it.** A probe on its hidden states finds the next dot along a curve far more often than the model does. The signal grows until the middle layers and then fades. See [page 4](04-where-lost.md).
4. **Training a few layers before the loss repairs much of it.** With the encoder frozen, LoRA on eight early or middle layers raises Qwen3-VL-8B from 29% to 62–70%. The same training on late layers gives nothing. The gain does not reach real cable photos. See [page 5](05-lora-fix.md).

## Terms used on every page

- **Answer:** the letter at the other end of the line from S.
- **Matched decoy:** a wrong letter on another line, about as far from S as the answer.
- **Gap:** the distance between the line from S and the line that runs beside it.
- **D**, or the *lead*: the share of replies that pick the answer, minus the share that pick the matched decoy, in percentage points. A model that judges only by the distance from S gets D near 0.
- **Clear gain** and **clear loss:** the 95% interval lies above or below zero. **Not firm:** the interval includes zero.
- **Intervals:** 95% bootstrap intervals over images, unless a table says otherwise.
