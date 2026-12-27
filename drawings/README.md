# Drawing generators

[Back to the overview](../README.md)

This folder holds the code that draws the images of the study. The files are copied unchanged from the team's repository, so their comments still use the team's working names and mention files that are not here. Table 1 gives the names used on these pages.

Every set below was rebuilt from this folder and compared with the images the models ran on. All of them are identical pixel for pixel.

## Setup

```
cd drawings
pip install -r requirements.txt
```

Python 3.10 or later. Pillow must be version 12.3.0 for identical pixels.

## The image sets

**Table 1: Image sets, their working names in the code, and the command that builds each.** Run the commands from this folder. The images go to `data/`, which git ignores.

| Set on these pages | Name in the code | Images | Command |
|---|---|---|---|
| Task 1, balanced test ([page 2](../02-shortcuts.md)) | SP4 | 900 | `python -m fix.sp4 build --out data/sp4` |
| Task 1, matched-decoy images | SP2 | 900 | `python -m stimuli.build_diag --out data/sp2 --arms SP2 --workers 8` |
| Task 1, same-side images | SP | 900 | `python -m stimuli.build_diag --out data/sp --arms SP --workers 8` |
| Task 2 ([page 4](../04-where-lost.md)) | SC | 200 | `python -m stimuli.build_single --out data/single_v1` |
| Task 2 without the line | SC, no line | 200 | `python -m lens.render_noline --set data/single_v1 --out data/single_v1_noline` |
| Training drawings ([page 5](../05-lora-fix.md)) | MX | 1,000 | `python -m fix.mix build --out data/mix_train --seed 0 --n 1000` |

Each command also writes a `manifest.csv` with one row per image: the file, the answer and the settings of the drawing.

- **Balanced test.** The generator rejects up to about 100,000 candidate scenes for each scene it keeps, so a search from nothing takes many CPU hours. `fix/sp4_states.csv` stores, for every scene, the state of the random stream just before the accepted candidate. The build then draws that candidate with the same code and checks the letters, the answer, the matched decoy and a pixel hash of every image. It takes a few seconds.
- **Matched-decoy and same-side images.** These builds search for their scenes and take much longer.
- **Task 2 without the line.** The build first redraws every image with the line and stops if one differs from the image in `--set`.
- **Training drawings.** `--seed 0` gives the 1,000 drawings of the first training run. Other seeds give new drawings of the same mix.

## Files

| File | What it does |
|---|---|
| `stimuli/scene.py` | Task 1 scenes: smooth lines that do not cross, with one stretch where two lines run side by side at a set gap |
| `stimuli/build_diag.py` | Builds the Task 1 sets and applies the controls for each version |
| `stimuli/build_gonogo.py` | Shared helpers for saving images and manifest rows. Its own image set was discarded |
| `stimuli/single_curve.py`, `stimuli/build_single.py` | Task 2: one curve with eight coloured dots |
| `stimuli/spiral.py` | The spiral drawings of our first pilot. The other modules take the dot colours and dot size from it |
| `lens/render_noline.py` | Task 2 with the line left out |
| `fix/sp4.py`, `fix/sp4_states.csv` | The balanced test and its stored scene states |
| `fix/mix.py` | The varied training drawings |

Only the `build` commands above work from this folder. The `report` commands in `fix/sp4.py` and `fix/mix.py` need the team's evaluation code, which is not here.

## Not included

- **Cable photos.** They come from the RealNLR set and are not ours to share.
- **Model code.** The code that runs the models, the probes and the LoRA training is in the team's repository.
