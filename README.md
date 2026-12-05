# ECE 285 HW3: Generating Histopathology Images with a Diffusion Model

Code for the Homework 3 report of ECE 285 Deep Generative Models (UC San Diego, Fall 2026),
by Florian Saewert (Technical University of Munich). Python 3.12 + PyTorch, managed by
[uv](https://docs.astral.sh/uv/).

## Results at a glance

A denoising diffusion model (DDPM, noise prediction, 1,000 steps) on 64 x 64 histopathology
patches (Kaggle `rushilprajapati/data-final`: 3,615 training, 531 validation, 1,033 test
patches). The report model `main-cos-simple` (cosine schedule, plain loss, U-Net with 7.43 M
parameters, 400 epochs, EMA weights) reaches a **test FID-2048 of 51.7 +- 1.4** and an
**Inception Score of 2.34** with DDIM (50 steps); DDPM (1,000 steps) gives 50.8 / 2.16.
Real training images give 20.7 / 3.09.

- **Clipping matters.** With the cosine schedule, every sampler that does not clip its guess of
  the clean image fails (FID 156-256): the very large last steps of this schedule blow up small
  errors. The linear schedule has small steps, so all four samplers work there.
- **The loss weighting matters as much as the network size.** Min-SNR, which counts the almost
  clean steps less, lowers validation FID by 12 % (150 epochs), as much as a twice as wide U-Net.
- **The loss is not the score.** The loss is flat after about 50 epochs, but validation FID
  keeps falling from 177 to 66.5 until epoch 375.

![Uncurated samples (DDIM, 50 steps)](homeworks/hw3/results/figures/samples.png)

*Uncurated samples of `main-cos-simple` (DDIM, 50 steps, EMA weights).*

![Loss and validation FID](homeworks/hw3/results/figures/loss_curves.png)

*Training and validation loss (overall and by noise level) and validation FID-2048.*

The report's tables: [`samplers_table.tex`](homeworks/hw3/results/figures/samplers_table.tex)
(test FID / IS per sampler) and [`grid_table.tex`](homeworks/hw3/results/figures/grid_table.tex)
(validation FID of the one-change runs). All runs: [`grid.csv`](homeworks/hw3/results/grid.csv)
and one folder per run in [`homeworks/hw3/results/`](homeworks/hw3/results/).

## Where to look

| What | File |
|---|---|
| Noise schedules, forward process `q_sample`, score, and the four samplers (DDPM, DDIM, reverse SDE, PF-ODE) | [`homeworks/hw3/models/diffusion.py`](homeworks/hw3/models/diffusion.py) |
| U-Net: time embedding, residual blocks, encoder / decoder | [`homeworks/hw3/models/unet.py`](homeworks/hw3/models/unet.py) |
| Losses: plain MSE, L1, Min-SNR | [`homeworks/hw3/losses.py`](homeworks/hw3/losses.py) |
| One training step (`diffusion_step`) and the training loop (EMA, validation FID, checkpoints, logs) | [`homeworks/hw3/train.py`](homeworks/hw3/train.py) |
| All experiments: main run, grid, extras, test evaluations | [`homeworks/hw3/run_grid.py`](homeworks/hw3/run_grid.py), [`notebooks/03_colab_grid.ipynb`](homeworks/hw3/notebooks/03_colab_grid.ipynb) |
| Step-by-step notebook (schedules, forward process, samplers) | [`homeworks/hw3/notebooks/02_diffusion_step_by_step.ipynb`](homeworks/hw3/notebooks/02_diffusion_step_by_step.ipynb) |
| FID and Inception Score, as in the course's Ignite tutorial | [`src/dgm/evaluation/metrics.py`](src/dgm/evaluation/metrics.py), [`homeworks/hw3/evaluate.py`](homeworks/hw3/evaluate.py) |
| Data: Kaggle download, near-duplicate-safe split, cached 64 px arrays | [`src/dgm/data/histopathology.py`](src/dgm/data/histopathology.py) |
| Settings with defaults | [`homeworks/hw3/config.py`](homeworks/hw3/config.py), [`homeworks/hw3/configs/base.yaml`](homeworks/hw3/configs/base.yaml) |
| Report tables and figures from the runs | [`homeworks/hw3/report_assets.py`](homeworks/hw3/report_assets.py) |

In `eval_<sampler>/metrics.json` of a run, the `std` is over the sampling repeats (3 for DDIM 50,
1 for the others). A tag that ends in `noclip` was sampled without clipping the clean-image guess.

## Reproduce

Needs Python 3.12 and uv. A CUDA GPU is used if present.

```bash
git clone https://github.com/Florian2142/ece285-dgm-hw3.git
cd ece285-dgm-hw3
uv sync                                             # environment from uv.lock
uv run pytest homeworks/hw3 -m "not slow"           # tests (synthetic data)
uv run python -m dgm.data.histopathology --sizes 64 # data: Kaggle download, split, 64 px arrays
```

All training ran on Google Colab (RTX PRO 6000): `uv run python -m hw3.make_colab_bundle`, upload
the zip to My Drive, then run `homeworks/hw3/notebooks/03_colab_grid.ipynb`. The same runs from the
command line:

```bash
uv run python -m hw3.run_grid                       # show the plan
uv run python -m hw3.run_grid --go --plans main grid extras
uv run python -m hw3.report_assets --run <main-cos-simple run folder>  # report tables, figures
```

A fresh clone must train the runs because checkpoints are not committed.

## Use of AI

I implemented the core of the diffusion model myself: the noise schedules, the forward process,
the score, the four sampler steps in `models/diffusion.py`, the U-Net in `models/unet.py`, and the
losses in `losses.py`. Close to the deadline, I first had AI fill these parts so the training runs
could start; I then deleted that code and wrote every part again myself, with AI explaining the
ideas to me. The runs in the report were trained on 4 December with the earlier AI-filled version;
my own code gives the same results with the same weights (DDIM 50 test FID 53.6 against 51.7,
within the spread of repeated sampling).

I decided which experiments to run. The experiment tooling (grid driver, Colab notebook, report
tables and figures), the supporting code (data processing, training loop, FID / IS evaluation),
and the tests were written with AI. AI also helped draft and revise the report.

## Layout

```
src/dgm/                  shared library: data, training, evaluation (FID / IS), utils
homeworks/hw3/            package `hw3`: model, losses, training, evaluation, configs, notebooks, tests
homeworks/hw3/results/    numbers and figures behind the report
tests/                    tests of the shared library
```
