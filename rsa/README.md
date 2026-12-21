# RSA: time-averaged and time-resolved codes in mouse and zebra finch models

Probes the benchmark StateNets of five units (Bagur 2025 ephys and 2-photon, Gosselin 2025 ephys and
2-photon, CRCNS-AA2) with synthetic sound families and natural sounds, and compares two population codes
of the predicted responses: the time-averaged code (each neuron's mean response over the window) and the
time-resolved code (neurons x 5-ms bins). No training of its own: the models are the benchmark's.

```bash
python -m rsa.plot                                # figure + break table from rsa/results/ (seconds)
python -m rsa.evaluate probes                     # regenerate every probe sound -> runs/rsa/probes/
python -m rsa.evaluate predict                    # seed-mean predictions of runs/benchmark/<unit>__statenet__seed{0-4}
python -m rsa.evaluate tables --out my_results    # result tables from those predictions
python -m rsa.plot --results my_results --out my_figures
```

`predict` needs the five seeds of each unit, trained with `python -m benchmark.train`
(`bagur_ephys`, `bagur_2p`, `gosselin_ephys`, `gosselin_ac`, `aa2`; `--units` and `--seeds` select a
subset, e.g. `--seeds 0` with only seed 0 trained). Smoke and capped runs are refused.

## Pipeline

| step | module | what |
|---|---|---|
| probes | `probes.py`, `sources.py`, `natural_clips.json` | 4 synthetic families x 32 sounds (500 ms, 65 dB SPL; mouse 4-32 kHz, finch 1-8 kHz, same abstract sounds, fixed seeds); 100 natural clips (86 ESC-50, 14 InsectSet459) band-passed to 2-8 kHz, each in 29 versions: original, 10 segment shuffles (10-480 ms, stored permutations, timing exact), 18 tempo changes (x2^-2 .. x2^2, phase vocoder, pitch kept) |
| input | `frontend.py` | each probe placed on Bagur's trial (0.5 s silence first), converted from pascals to each dataset's units (Bagur +23.66 dB, Gosselin +9.73 dB re one int16 step; AA2 15.48 dB song-anchored gain) and through the unit's own front end; reproduces the stored training inputs |
| predictions | `predict.py` | mean over the 5 seeds of the best-on-val StateNets, read on Bagur's window (-5 .. 755 ms); 5-ms units minus each neuron's pre-stimulus mean; 2-photon units on frames (Bagur's 31.7 ms through the model's own pooling, Gosselin's 43.5 ms on the probe trial) |
| analysis | `analysis.py` | families: mean r between different sounds for each code, gap = time-averaged - time-resolved; sound controls: the model input as a population (one band = one neuron); natural sounds: similarity of each version to its original, time-averaged and aligned time-resolved (the original's response put through the version's time map, after the population's latency), each normalised by the similarity between different clips; break point = where the clip mean falls to 0.5 |

Populations: Bagur IC, TH (ephys) and IC, TH, AC (2-photon); Gosselin CN, IC (ephys) and AC (2-photon),
gated to neurons with Sahani-Linden SNR >= 0.01; AA2 MLd, OV, Field L (L1, L2a, L2b, L3, L) and CM.

## Results shipped

`results/`: `family_gaps.csv`, `sound_controls.csv`, `natural_curves.csv`, `breaks.csv`,
`populations.csv` (long format) and `panel_a.json` (the similarity matrices and the two rasters), made
from the paper's checkpoints. `figures/`: the figure and `breaks.md`.

## Differences from the paper figure

- Point estimates only: the paper's 95 % intervals (bootstrap over sounds and neurons) and its paired
  tests are left out; the break table gives no intervals.
- Panel A's network drawing and animal icons are not redrawn (see the paper); the example spectrograms
  are chosen by index (`plot.EXAMPLES`), as the paper's were picked by eye.
- Supplementary Fig. S1 (model vs recorded gaps) is not reproduced.

## Data and downloads

The units' datasets as in the benchmark (`data_paths.json` keys `bagur`, `gosselin`, `aa2`). The natural
probes need ESC-50 (Piczak 2015, ACM Multimedia, doi:10.1145/2733373.2806390; CC BY-NC 3.0; about 600 MB, downloaded from GitHub) and 14 recordings of
InsectSet459 v1.1 (Faiß & Stowell, Zenodo 10.5281/zenodo.18554693, CC BY 4.0; each recording keeps its
own licence, in `natural_clips.json`; only the 14 files, about 90 MB, are extracted from the record's
16 GB Test.zip). Keys `esc50` (the folder holding `audio/`) and `insectset459` (a folder of the WAVs) in
`data_paths.json` point to copies you already have.

## Tests

`tests/test_rsa_*.py`. With `PAPER_DATA_TESTS=1`, the data tests check that a training sound of each unit
through the probe path gives back its stored input, the 2-photon frame pooling, and the population sizes;
with `RSA_PAPER_PROBES` set, that regenerated natural probes equal the paper's.

## Compute

Probes: about 30 s and 2 GB. Predictions: about 8 min on an Apple M5 Pro (MPS) for the five units, the
large one being Bagur 2-photon (29,319 neurons); several GB of cache in `runs/rsa/preds/`. Tables: about
20 min on one CPU (the aligned similarity of 10 populations).
