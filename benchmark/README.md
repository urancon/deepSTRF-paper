# Benchmark

Seven population models on 15 datasets (16 spokes: AA1 is scored on its 100 cells inside the
AA2 model), 5 seeds each: 525 runs.

```bash
python -m benchmark.plot                                  # figure from results/neurons.csv.gz
python -m benchmark.train --list                          # the 525 run ids, L before LN
python -m benchmark.train ns1__statenet__seed0            # one run -> runs/benchmark/<id>/
python -m benchmark.train ns1__statenet__seed0 --smoke    # tiny data, 2 epochs -> runs/smoke/<id>/
python -m benchmark.train ns1__statenet__seed0 --max-epochs 60 --out runs/check  # a short run
python -m benchmark.evaluate ns1__statenet__seed0         # test scores -> runs/benchmark/<id>/neurons.csv
python -m benchmark.compare runs/benchmark/ns1__statenet__seed0  # curve and score vs the paper's seeds
python -m benchmark.evaluate --collect --out mine.csv.gz  # every scored run in one table
python -m benchmark.plot --table mine.csv.gz --out my_figures
python -m benchmark.evaluate --hub                        # score the 18 published seed-0 models
python -m benchmark.units_table                           # supplementary dataset table
```

## Recipe

| | |
|---|---|
| data | `common/data.py`: loader settings per dataset, frozen splits, spectrogram divided by one std of the seed-0 train + validation sounds, responses not normalised |
| models | `common/models.py`: L, LN, NRF, WingertCNN, Transformer (windowed, 250 ms), StateNet, ICNet (waveform input; linear output on the 4 signed datasets); width set by the dataset's size tier |
| loss, lr | MSE, AdamW lr 1e-3, weight decay 1e-4; ICNet Poisson loss, lr 4e-4 |
| schedule | early stopping on the raw validation cc; after 25 epochs without a 0.1 % gain the lr drops once (x0.2), 25 more epochs without a new best end the run; best validation weights kept |
| specifics | L1 on the BatchNorm-folded STRFs of L, LN, NRF; LN fitted in two stages from L; StateNet and ICNet outputs start at the mean training response; StateNet on Wingert trains on sequences cut in 4; 2-photon datasets: models run at 5 ms, output averaged onto the imaging frames |
| scoring | `common/score.py`: test cohort = neurons with a non-flat test PSTH; raw cc and Schoppe cc_norm per neuron; AA4, Gosselin and Bagur report neurons with SNR > 0.01 |

## Compute

About 685 A100-hours for the 525 runs, 479 of them on Wingert 2026 (whose ICNet needs an 80 GB
GPU). Without Wingert, about 205 hours; seed 0 only, about 137 hours. The small datasets (NS1,
AC1, Le) train on a laptop in minutes to an hour per run. On a Mac, ICNet trains on the CPU:
PyTorch's MPS backend returns wrong gradients for it (`VALIDATION.md`, section 4).

| dataset | GPU-hours (5 seeds, 7 models) |
|---|---|
| Wingert 2026 | 479 |
| Bagur 2p | 64 |
| AA4 | 30 |
| Espejo 2019 | 25 |
| Gosselin ephys | 23 |
| Gosselin 2p | 16.5 |
| Downer 2025 | 15 |
| NAT4 | 10 |
| Bagur ephys | 8 |
| AC1 Wehr | 6 |
| AA2 | 4.5 |
| Le 2025 | 1.8 |
| NS1 | 1.4 |
| AC1 Asari A1 | 1.0 |
| AC1 Asari MGB | 0.9 |

## Files

- `runs.yaml`, `runs.py`: the run list.
- `results/neurons.csv.gz`: test score of every neuron in every run of the paper.
- `results/curves.csv.gz`: validation curve (median over neurons, per epoch) of every run of the paper.
- `results/units.csv`, `figures/units_table.tex`: dataset sizes.
- `figures/`: the figure (`benchmark_spiders`) and its 16 x 7 values (`spoke_values.csv`).
- `VALIDATION.md`: how this code was checked against the runs of the paper.
