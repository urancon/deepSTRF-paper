# deepSTRF-paper

Code that reproduces the results figures of the deepSTRF paper, from training to the final plot,
with the public [deepSTRF](https://github.com/urancon/deepSTRF) library (version 0.1.2) and public
datasets.

| folder | figure | status |
|---|---|---|
| `benchmark/` | seven models on 15 datasets (16 spokes) | done |
| `rsa/` | spatial vs spatio-temporal similarity in mouse and finch models | to come |
| `readout/` | joint ferret model: readout map, response properties, decoding | to come |
| `scaling/` | model size, data scaling, pooling datasets, pre-training | to come |

Each folder has the same commands: `train` (one run per call, listed in `runs.yaml`),
`evaluate` (test scores of trained runs), `plot` (figure from the shipped result tables).
The result tables of our own runs ship in `<folder>/results/`, so every figure can be
redrawn in seconds without data or GPU.

## Install

```bash
conda create -n deepstrf-paper python=3.11
conda activate deepstrf-paper
pip install -e ".[dev]"
```

## Data

`train` and `evaluate` load the datasets with deepSTRF's loaders. By default they are downloaded
into deepSTRF's cache (`download=True`). To use copies you already have, write a
`data_paths.json` at the repository root mapping dataset keys to folders, e.g.

```json
{"nat4": "/data/NAT4/8044773", "aa2": "/data/crcns/aa2"}
```

Keys: `ns1`, `nat4`, `espejo`, `wingert`, `aa2`, `aa4`, `ac1`, `downer`, `le`, `gosselin`,
`bagur`. The CRCNS datasets (AA2, AA4, AC1) need a free account at crcns.org for the download.
All datasets together take about 105 GB.

No audio, neural data or model weights are stored in this repository. The train/validation/test
splits of seeds 0 to 4 are, by stimulus name, in `splits/`.

## Tests

```bash
pytest                                           # no data needed, a few seconds
PAPER_DATA_TESTS=1 pytest -m "not slow" -k ns1   # also builds one small dataset and fits tiny models
```

With `PAPER_DATA_TESTS=1`, the tests build the datasets they name and download any that are
missing. Without `-k`, that is every dataset (about 105 GB, CRCNS account needed). Tests marked
`slow` build the large datasets and take up to an hour each; `-m "not slow"` leaves them out.

## Deviations from the runs behind the paper

The runs in the paper were trained with an earlier development version of deepSTRF and our
cluster scripts. This repository rebuilds the same models, data and protocol on deepSTRF 0.1.2;
the checks are in `benchmark/VALIDATION.md`. Retrained numbers differ from the shipped ones within
seed-to-seed variation, for these reasons:

- **Initialisation and data order are not bit-identical.** Part of the seed-0 runs were trained on
  a laptop GPU (Apple MPS), the rest on NVIDIA A100s, and the old scripts drew random numbers in
  a slightly different order.
- **CRCNS AA2 duplicates.** The loader used for training listed 12 sounds twice (the second entry
  holding one neuron's copy of a recording); deepSTRF 0.1.2 lists each sound once. Those 12 split
  entries no longer exist (2 of them were test entries whose sound is a training sound), so the
  AA2 test set has 27 sounds instead of 29, and the input scale (one std over the training and
  validation sounds) is 2 % lower.
- **Espejo 2019 test sound `Oxford_male2b`** contains an excerpt of a training sound. The split is
  kept as trained.
