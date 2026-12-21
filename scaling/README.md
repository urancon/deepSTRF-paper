# Scaling figure: model size, data quantity, pooled datasets, pretraining

Five panels: (A) model size at full data, (B) data scaling within a dataset, (C) composition of the pooled datasets,
(D) gain of joint training on pooled datasets, (E) training strategies (from scratch, fine-tuned from a pretrained
core, frozen core, joint). Definitions of every score: the docstrings of `evaluate.py` and `plot.py`.

```bash
python -m scaling.plot                                    # figure + text_numbers.md from scaling/results/, seconds
python -m scaling.train --list [--panel A|B|D|E]          # the 392 runs
python -m scaling.train RUN_ID [--smoke]                  # one run (runs/scaling/RUN_ID)
python -m scaling.evaluate RUN_ID ...                     # its test scores (neurons.csv)
python -m scaling.evaluate --tables                       # every scored run -> scaling/results/
```

| panel | runs | run ids | paper compute (A100-h) |
|---|---|---|---|
| A | 75 + the benchmark's own runs at the benchmark size | `size__<unit>__<model>__t<tier>__seed<k>` | 161 |
| B | 206 | `stim__…__n<n>__seed<k>`, `pop__…__N<N>g<g>__seed<k>` | 23 |
| C | none (data statistics, `stats.py`, `inputs/composition.json`) | | 0 |
| D | 66 | `joint__<arm>__icnet__seed<k>`, `finch__<unit>__statenet__fold<k>` | 820 (Wingert combinations ~700) |
| E | 45 + reused (A's XL fits, benchmark AA2, the joint model of D) | `ft__…`, `ns1f__…`, `finch__…__seed<k>` | 40 |

Four kinds of run, all on `common/`:
- single-dataset fits with the benchmark recipe, at another size tier, on a nested subset of the training sounds
  (each kept sound repeated so that an epoch is about the full training set) or on a population of neurons;
- joint fits on any combination of the four ferret datasets, and each dataset alone in the same pipeline
  (`common/joint.py`): ICNet XL (alone NAT4 / Espejo / NS1 at L), batch 16 (32 with Wingert, 1 for NS1 alone);
- zebra-finch units in AA2's input format, alone or concatenated (`common/finch.py`), StateNet M;
- fine-tuning from a pretrained core (`common/finetune.py`): the benchmark's Wingert ICNet (XL) or the AA4 StateNet in
  AA2's format (M), core at 0.1 x the learning rate or frozen; a fine-tuning run needs its source trained first.

Frozen inputs: `splits/scaling/` (sound subsets, populations, the Le and NS1 folds, the joint and finch splits) and
`inputs/` (the 64 reference neurons of panel B, the finch format constants, the shared sound of panel C), exported
once from the paper's runs. `results/` holds the tables of the paper's runs (not retrained here); `VALIDATION.md`
compares them with the figure.
