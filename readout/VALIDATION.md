# Validation of the readout pipeline

`python -m readout.evaluate` was run on the paper's joint model (seed 0, best-on-validation weights, converted
to this repository's format; the weights are not shipped). Its tables were compared with the analysis
files behind the paper. Those tables are the ones shipped in `results/`.

## Per neuron (4,649 neurons, same order)

| quantity | NaN pattern | max abs. difference | median |
|---|---|---|---|
| readout bias | same | 5e-6 | 3e-6 |
| test raw cc / cc_norm | same | 6e-4 / 3e-3 | 2e-7 / 1e-4 |
| UMAP coordinates | same | 5e-6 | 3e-6 |
| ridge STRF test R² / cc | same | 3e-4 / 4e-4 | 3e-8 / 2e-7 |
| best frequency (relative) | same | 4e-4 | 6e-7 |
| latency (ms) / balance | same | 6e-3 / 5e-4 | 3e-5 / 8e-8 |
| SNR (relative) | same | 9e-3 (3 Espejo neurons) | 7e-7 |
| timescale (ms) | same | 0.56 (9 Espejo neurons) | 4e-5 |
| onset / offset response | same | 6e-5 / 3e-5 | 2e-7 |
| firing rate (relative) | same | 3e-4 | 2e-9 |

The test scores differ by float rounding (CPU here, GPU for the paper). The cause of the few Espejo SNR /
timescale differences was not traced; they move no quoted number.

## Decoding (panel D)

Every readout score and every 95 % bootstrap interval, within Wingert (3 labels x 3 schemes + depth) and
transferred (NAT4 area, NS1 isolation, NS1 depth), is identical to the paper to three decimals, and so is every
rate + SNR baseline score.

## Numbers in the text

All reproduced to the quoted precision: own-dataset share of 15 neighbours (NAT4 46 %, Espejo 42 %, NS1 98 %);
STRF of readout neighbours r 0.14 vs 0.005 (other site) and 0.08 vs 0.003 (other dataset), above baseline for
98 % / 93 % of neurons; map smoothness within Wingert (rate 0.80, BF 0.74, latency 0.57, balance 0.33, timescale
0.40, onset 0.47, offset 0.32, SNR 0.69, bias 0.67, cc_norm 0.57); BF vs rate -0.03; onset vs offset -0.42; 3.6 %
beyond ±2; medians (rate, BF, timescale) and the share of negative balance per dataset; area neighbour share
70 vs 62 %; bias vs log rate 0.87; SNR vs cc_norm 0.51; narrow-spike inference (NAT4 mean P 0.20, kNN vs
logistic agreement 90 %, kappa 0.60).

## Choices made to match the paper's scripts

- UMAP runs on float32 cosine distances, with umap-learn 0.5.12 and pynndescent 0.7.0 (`pip install -e ".[readout]"`).
  Float64 distances or other versions give a different, equally valid map; the map-based numbers then move
  in the second decimal.
- Wingert firing rates use its estimation sounds only (its 6 test sequences left out).
- Map smoothness of SNR (clipped at 0.01) and timescale is computed on log values, as the maps show them.
- The kNN vs logistic agreement on NAT4 narrow-spike inference was not in a script of the paper; the definition
  here (both decoders trained on all Wingert neurons, neurons classified alike at P > 0.5) gives the quoted values.

## Training

`python -m readout.train joint4__icnet__seed0 --smoke` runs end to end (4.5 min on a laptop CPU, tested).
A full retrain was not run: the paper's run took 985 min (88 epochs, best at 44) on one A100. Its numbers would differ from the shipped ones
within seed-to-seed variation.
