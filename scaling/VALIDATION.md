# Validation of the scaling pipeline

No run was retrained for this repository. `results/` holds the tables of the paper's 392 scaling runs and the 21
benchmark runs the figure reuses, built by the repository's own aggregation (`evaluate.py`, `tables.py`) from the
runs' per-neuron test scores (deepSTRF 0.1.2 cc_norm, identical to 0.1.1's). Every run was found.

## Against the figure (v3, the 0.1.1 cc_norm)

| panel | compared | result |
|---|---|---|
| A model size | 24 points (dataset x tier): fits kept / failed, mean, s.d. | identical (3 decimals) |
| B data scaling | 24 points: reference-neuron medians and training neuron-hours | identical (neuron-hours to the 6 digits stored) |
| D joint gain | 37 (dataset, partners) changes and s.d. | identical (3 decimals) |
| E strategies | 51 per-seed medians | 45 identical; Espejo and Le differ by up to 0.003 |

Panel E: some of the paper's fine-tuning and Le runs stored the lower median over neurons (the lower of the two middle
values, as `torch.median` returns) instead of the median; this repository uses the median everywhere. All 51 values
are reproduced to 5e-7 by one or the other; the bars move by at most 0.003.

## The numbers quoted in the text

`figures/text_numbers.md` lists them next to paper v12, which used the earlier cc_norm estimator (figure v2): most
agree, the rest move by 0.001 to 0.003.

## The repository's scoring on the paper's checkpoints

Seven paper checkpoints, one per kind of run, were loaded into the repository's models and scored with its own data
and code (`evaluate.score_run`); per-neuron test cc_norm against the paper's:

| run | neurons | missing values | max abs. difference | median |
|---|---|---|---|---|
| size__nat4__icnet__tS__seed0 | 1116 | same | 3.5e-4 | 1.5e-5 |
| stim__nat4__icnet__n64__seed1 | 1116 | same | 2.8e-6 | 2.6e-7 |
| pop__le__statenet__N16g0__seed0 | 16 | same | 7.3e-7 | 2.3e-7 |
| joint__nat4_ns1__icnet__seed1 | 1235 | same | 7.7e-5 | 7.8e-6 |
| ft__ns1f__icnet__ft_frozen__seed0 | 119 | same | 6.9e-7 | 2.6e-7 |
| ft__le32__statenet__ft_full__seed0 | 445 | same | 7.4e-5 | 2.5e-7 |
| finch__aa2aa4le__statenet__fold0 | 2272 | same | 0.071 (4 neurons > 1e-3) | 7.9e-6 |

The finch concatenation differs on 4 of 2,272 neurons (dataset medians within 4e-5): AA2 is read through deepSTRF
0.1.2's loader, which lists 12 duplicated sounds once (as the benchmark AA2 unit; the finch AA2 is rescaled to the
paper's input scale, 0.4415 instead of the 0.4323 the shorter list gives).

## Code

- Frozen inputs: the splits, subsets, populations and folds in `splits/scaling/` were exported from the training
  harness and checked against the runs' own records (sizes, nesting, NS1 / Le folds disjoint, shared sounds in one
  split; `tests/test_scaling_inputs.py`).
- Every kind of run passes `--smoke` on a laptop CPU (tests: a 16-sound NAT4 subset at XL, a 16-neuron Le population
  on fold 1, a NAT4 + NS1 joint fit on fold 1, a finch concatenation, fine-tuning full and frozen from a Wingert
  core).
- Full retrains were not run (~1,100 A100-hours in the paper).
