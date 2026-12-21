# RSA validation

The paper's 25 StateNet checkpoints (5 units x 5 seeds, best-on-val) were converted into this repository's
run format and passed through the whole pipeline (`rsa.evaluate probes`, `predict`, `tables`). The tables
in `results/` are that output. They were compared with the paper's own result files.

## Probes

- Synthetic families: the 256 sounds (128 per species) equal the paper's bit for bit.
- Natural probes: regenerated `orig`, `shf120`, `tmp2` and `tmp0.972` of the clips checked equal the
  paper's bit for bit in both species (`tests/test_rsa_probes.py::test_natural_probes_match_the_paper`).
  The source recordings downloaded by `rsa/sources.py` (ESC-50 from GitHub; the 14 InsectSet459 files
  extracted from Zenodo's Test.zip) are byte-identical to the copies the paper used (100 of 100).
- Front end: a training sound of Bagur ephys, Gosselin ephys and AA2, converted to pascals and passed
  through the probe path, gives back the unit's stored model input (`tests/test_rsa_frontend.py`).

## Numbers

Maximum absolute difference from the paper's result files (`untracked/rsa_gap/results` of the paper's
analysis):

| measure | n | mouse | zebra finch (AA2) |
|---|---|---|---|
| family gaps (panel B) | 48 | < 5e-5 | 0.0009 |
| sound controls (panel B) | 20 | 0.0002 | < 1e-8 |
| latency (ms) | 10 | 0 | 0 |
| natural, time-averaged (panel C) | 280 | < 5e-5 | 0.0007 |
| natural, aligned time-resolved (panel C) | 280 | < 5e-5 | 0.0032 |
| break points, log2 units | 60 | < 5e-5 | 0.008 |
| panel A means (0.55 / 0.46 / gap +0.090) | 3 | 0 | |

No break point is beyond the grid in one analysis and not in the other. The largest break difference is
CM's integration window: 66.1 ms here, 65.8 ms in the paper.

## Why AA2 differs slightly

deepSTRF 0.1.2 lists each AA2 sound once, where the training-time loader listed 12 sounds twice
(`common/data.py`, `DROPPED_DUPLICATES`). The input scale, one std over the seed-0 training and validation
sounds, is therefore 0.4323 here against 0.4415 at training, so the AA2 models see inputs 2 % louder than
in the paper's analysis. The mouse units have identical scales and reproduce the paper exactly.

## A device pitfall

On Apple's MPS backend, PyTorch returned wrong values for some elements of a batch whose output is very
large (Bagur 2p: 16 sounds x 29,319 neurons x 298 bins; errors up to 0.25 for 6 of 16 sounds), while the
same model with one sound per batch matched the paper to 7e-6. `predict.py` caps a batch at 2^24 output
values; the Bagur 2p gaps then match the paper (they were off by up to 0.03 before).
