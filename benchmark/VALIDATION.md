# How the benchmark code was checked

The runs behind the paper were trained with our earlier scripts and a development version of
deepSTRF. This folder rebuilds them on deepSTRF 0.1.2. Four checks, from cheapest to most
expensive. Numbers are filled in as the checks complete.

## 1. Same models

`tests/test_models.py`: all 105 trained configurations (7 models x 15 datasets) are rebuilt with
exactly the parameter count recorded at training time.

## 2. Same data, same scores

The splits in `splits/` were exported from the training scripts. For every dataset the new
loaders give the same neurons, the same split sizes (except the AA2 duplicates, see the README)
and the same input scale (`tests/test_data.py`).

The checkpoints of the paper (kept locally, not published) were loaded into the new model
builders and scored with `common/score.py`; per-neuron test scores agree with
`results/neurons.csv.gz`:

| dataset | runs checked | largest per-neuron difference in cc_norm |
|---|---|---|
| NS1 | 35 (7 models x 5 seeds) | 1.1e-6 |
| AC1 Wehr | 35 | 1.2e-6 |

The 18 published seed-0 models on Hugging Face, scored the same way (`evaluate --hub`):
see section 4.

## 3. Every run starts

`train --smoke` (a few stimuli and neurons, 2 epochs) on seed 0 of every model and dataset.

## 4. Retraining lands where the paper's runs did

Seed 1 retrained from scratch with `benchmark.train` on a laptop (Apple M5 Pro, MPS), compared
with the mean and SD over the 5 seeds of the paper's runs.
