# How the benchmark code was checked

The runs behind the paper were trained with our earlier scripts and a development version of
deepSTRF. This folder rebuilds them on deepSTRF 0.1.2. Four checks, from cheapest to most
expensive. Only the last one trains models to the end, on one seed of two small datasets; the
first two already cover every model and dataset.

## 1. Same models

`tests/test_models.py`: all 105 trained configurations (7 models x 15 datasets) are rebuilt with
exactly the parameter count recorded at training time.

## 2. Same data, same scores

The splits in `splits/` were exported from the training scripts. For all 15 datasets, the new
loaders give the same neurons, the same split sizes (except the AA2 duplicates, see the README)
and the same input scale (`tests/test_data.py`, `tests/test_units_table.py`; run with
`PAPER_DATA_TESTS=1`; the large datasets are the tests marked `slow`).

The checkpoints of the paper (kept locally, not published) were loaded into the new model
builders and scored with `common/score.py`: seed 0 of all 105 configurations, and all 5 seeds of
NS1, AC1 Wehr, AA2 and Le (217 runs). In every run the scored neurons are the same as in
`results/neurons.csv.gz`. Per-seed median cc_norm (the number each spoke of the figure averages
over seeds) and per-neuron cc_norm agree as follows:

| dataset | runs | largest difference in the median | largest difference for one neuron |
|---|---|---|---|
| NS1 | 35 | 5e-7 | 1e-6 |
| AC1 Wehr | 35 | 7e-7 | 1e-6 |
| AC1 Asari | 7 | 5e-7 | 1e-6 |
| AC1 MGB | 7 | 5e-7 | 8e-7 |
| CRCNS AA2 | 35 | 3e-3 | 0.20 (1 or 2 neurons per run) |
| Le 2025 | 35 | 9e-6 | 4e-3 |
| CRCNS AA4 | 7 | 3e-7 | 1e-4 |
| Downer 2025 | 7 | 3e-7 | 5e-4 |
| Espejo 2019 | 7 | 7e-6 | 1e-3 |
| NAT4 | 7 | 5e-7 | 4e-4 |
| Gosselin 2025 ephys | 7 | 4e-7 | 0.023 (9 neurons, see below) |
| Gosselin 2025 2p | 7 | 1e-6 | 3e-4 |
| Bagur 2025 ephys | 7 | 5e-7 | 4e-4 |
| Bagur 2025 2p | 7 | 7e-6 | 4e-4 |
| Wingert 2026 | 7 | 5e-7 | 2e-3 |

Two datasets differ beyond float precision, for known reasons:

- **AA2**: deepSTRF 0.1.2 lists each sound once (README, Deviations), so the input scale is 2 %
  lower and the neurons that heard a removed duplicate change. Models whose correlation does not
  depend on the input scale are unaffected: the median per-neuron difference is 2e-7 for Linear
  and ICNet (which reads waveforms), against about 1e-3 for the other models. Averaged over the 5
  seeds, the AA2 spokes move by about 1e-3.
- **Gosselin ephys, LN**: 9 neurons with SNR below the reporting cut-off (0.01), where LN's output
  is saturated. The paper's prediction for them was exactly constant (cc set to 0), the rescored one
  carries float noise (cc about +-0.01), on CPU and MPS alike. They are not part of the figure.

The published seed-0 models on Hugging Face for NS1, AA2 and Le, loaded with `from_pretrained`,
give the same per-neuron scores to 5e-4 (`tests/test_score.py`).

## 3. Every run starts

`benchmark.train --smoke` (a few stimuli of each split, at most 32 neurons with data in all three, 2 epochs) on seed 0 of every
model and dataset: 105 of 105 runs complete.

## 4. Retraining lands where the paper's runs did

Seed 1 of NS1 and AC1 Wehr, 7 models each, retrained from scratch with `benchmark.train` on a
laptop (Apple M5 Pro), scored with `benchmark.evaluate` and compared with `benchmark.compare`.
Median cc_norm; the paper's mean and SD are over its 5 seeds.

| run | retrained | paper, mean +- SD | z |
|---|---|---|---|
| NS1 Linear | 0.667 | 0.669 +- 0.007 | -0.2 |
| NS1 LN | 0.685 | 0.688 +- 0.013 | -0.3 |
| NS1 NRF | 0.704 | 0.723 +- 0.005 | -3.4 |
| NS1 WingertCNN | 0.772 | 0.773 +- 0.012 | -0.1 |
| NS1 Transformer | 0.737 | 0.755 +- 0.008 | -2.1 |
| NS1 StateNet | 0.808 | 0.817 +- 0.008 | -1.1 |
| NS1 ICNet (CPU) | 0.736 | 0.743 +- 0.026 | -0.3 |
| AC1 Wehr Linear | 0.276 | 0.268 +- 0.014 | +0.6 |
| AC1 Wehr LN | 0.293 | 0.309 +- 0.018 | -0.9 |
| AC1 Wehr NRF | 0.296 | 0.288 +- 0.016 | +0.5 |
| AC1 Wehr WingertCNN | 0.329 | 0.309 +- 0.009 | +2.2 |
| AC1 Wehr Transformer | 0.295 | 0.298 +- 0.014 | -0.2 |
| AC1 Wehr StateNet | 0.426 | 0.404 +- 0.021 | +1.1 |

Ten of 13 runs fall within 2 SD. The other 3 sit on narrow spreads: the 5 paper seeds of NS1 NRF
span 0.716 to 0.730, and the retrained run reached the same best validation cc as the paper's
seed 1 (0.619 against 0.619). We read them as run-to-run variation that 5 seeds underestimate.
The same seed does not reproduce the same run: it fixes the split, but the starting weights and
the batch order also depend on the device and on the order in which the code draws random numbers.

**ICNet does not train correctly on Apple MPS.** On a 15 s, 96 kHz AC1 Wehr sound, PyTorch's MPS
backward pass returns the gradient of ICNet's first encoder layer 108 % away from a float64
reference (second layer: 10 %), while CPU float32 is within 0.1 %. The forward pass is exact,
which is why the scores of section 2 hold on MPS. Trained on MPS, NS1 ICNet took 88 epochs to pass
a validation cc of 0.3 (the paper's seeds: 23 to 41) and ended at 0.659; AC1 Wehr ICNet ended at
0.197 (paper: 0.387 +- 0.033). The error depends on the input and we did not isolate what
triggers it. `benchmark.train` therefore trains ICNet on CPU when no CUDA GPU is present, and
refuses `--device mps` for it; NS1 ICNet retrained on CPU lands at 0.736. The other models compute
the same gradients on MPS as on CPU.

## Checking your own runs

```bash
python -m benchmark.train ns1__nrf__seed2 --max-epochs 60 --out runs/check
python -m benchmark.compare runs/check/ns1__nrf__seed2         # curve next to the paper's seeds
python -m benchmark.train ns1__nrf__seed2 --out runs/benchmark  # full run
python -m benchmark.evaluate ns1__nrf__seed2 --runs runs/benchmark
python -m benchmark.compare runs/benchmark/ns1__nrf__seed2    # + test score vs the paper's seeds
```

Keep capped runs in their own folder: `benchmark.train` refuses to train into a folder that holds
a finished run of another kind (smoke, or another `--max-epochs`), and `benchmark.evaluate
--collect` leaves such runs out of the table. The curve view is not a test (correct runs often leave the range of the paper's 5
seeds for a while), but a run still near 0 when the paper's seeds are well above it has a problem.
