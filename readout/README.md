# Readout figure: the joint ferret model

One ICNet (XL) trained jointly on four ferret datasets (NAT4, Espejo, NS1, Wingert 2026; 4,649 neurons), then
analysed through its per-neuron readout vectors.

```bash
pip install -e ".[readout]"                          # pinned umap-learn / pynndescent / scikit-learn
python -m readout.train joint4__icnet__seed0         # ~16 h on one A100; --smoke for a 2-epoch check
python -m readout.evaluate                           # ~1 h CPU, ~25 GB RAM: tables in readout/results/
python -m readout.plot                               # figure + supplement + text_numbers.md, seconds
```

| file | what |
|---|---|
| `train.py` | the joint fit (`common/joint.py`: data, split `splits/joint4.json`, scaling, chunking) |
| `neurons.py` | readouts, test scores, labels from the dataset metadata |
| `recordings.py`, `properties.py`, `strf.py` | response properties from the recordings: rate, SNR, timescale, onset / offset, ridge STRF and its lobes |
| `map.py` | UMAP map, smoothness, neighbour shares, STRF neighbours |
| `decode.py` | label decoding with site bootstrap, narrow-spike inference |
| `icons.json` | the 17 neurons drawn as icons in panel A |
| `results/` | tables from the paper's model (`neurons.csv.gz`, `icon_strfs.json`, `decode.json`, `text_numbers.json`) |

Each module's docstring gives the exact definitions. The check against the paper's analysis is in
`VALIDATION.md`.
