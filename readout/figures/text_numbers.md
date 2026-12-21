# Numbers quoted in the readout section

From `readout/results/text_numbers.json` and `decode.json` (joint ICNet, seed 0).

- **own_share_15nn**: `{"espejo": [0.4202469135802469, 0.11596385542168675], "nat4": [0.4600955794504182, 0.2398881239242685], "ns1": [0.9781512605042016, 0.025387263339070567], "wingert": [0.8585247042449548, 0.6181153184165232]}`
- **strf_neighbours**: `{"other_site": {"all": [0.14046092336891094, 0.005438600097949503], "frac_gt": 0.9776295977629598, "espejo": [0.13350808563287508, 0.005375547590196329], "nat4": [0.11949978523418256, 0.00474893482257252], "ns1": [0.5267314300379398, 0.15460256066156272], "wingert": [0.14602660262094735, 0.004450905839331939]}, "other_dataset": {"all": [0.07714961573735438, 0.003377644026838499], "frac_gt": 0.9331038933103893, "espejo": [0.11272172741933134, 0.006147861068266695], "nat4": [0.08886728901210485, 0.003743639975534948], "ns1": [0.22096990898192684, 0.006045625984831858], "wingert": [0.0667092396683513, 0.002592035212947737]}}`
- **strf_test_cc_median**: `{"nat4": 0.31, "espejo": 0.308, "ns1": 0.607, "wingert": 0.22}`
- **smoothness_wingert**: `{"rate": 0.801, "bf_log": 0.741, "latency": 0.571, "balance": 0.329, "onset": 0.472, "offset": 0.315, "bias": 0.672, "cc_norm": 0.567, "timescale_log": 0.399, "snr_log": 0.693}`
- **bf_vs_rate_all**: `-0.028`
- **onset_vs_offset_all**: `-0.418`
- **onoff_beyond_2_pct**: `3.6`
- **bias_vs_log_rate_all**: `0.873`
- **snr_vs_cc_norm_all**: `0.511`
- **median_rate_hz**: `{"nat4": 4.588, "espejo": 7.481, "ns1": 10.071, "wingert": 4.383}`
- **median_bf_khz**: `{"nat4": 0.96, "espejo": 2.974, "ns1": 7.936, "wingert": 1.859}`
- **median_timescale_ms**: `{"nat4": 53.804, "espejo": 73.936, "ns1": 19.591, "wingert": 93.484}`
- **negative_balance_pct**: `{"nat4": 28.3, "espejo": 27.3, "ns1": 0.0, "wingert": 27.1}`
- **no_lobe_pct**: `2.8`
- **area_neighbour_share**: `{"wingert": [0.697, 0.616], "nat4": [0.616, 0.577]}`
- **single_neighbour_share**: `{"wingert": [0.623, 0.541], "ns1": [0.534, 0.403]}`
- **narrow_inference**: `{"wingert_narrow_share": 0.16597077244258873, "knn": {"nat4": {"mean_p": 0.20109704614270799, "frac_over_half": 0.17114695340501793}, "espejo": {"mean_p": 0.3313354872795145, "frac_over_half": 0.3277777777777778}, "ns1": {"mean_p": 0.45881134472809254, "frac_over_half": 0.5798319327731093}}, "logistic": {"nat4": {"mean_p": 0.1828861474927486, "frac_over_half": 0.11200716845878136}, "espejo": {"mean_p": 0.2330972085484753, "frac_over_half": 0.1648148148148148}, "ns1": {"mean_p": 0.1752526604813597, "frac_over_half": 0.06722689075630252}}, "nat4_agreement": 0.9014336917562724, "nat4_kappa": 0.5973841118246279}`

## Decoding (score [95 % CI over sites]; baseline = rate + SNR)

| label | scheme | readout | baseline | readout - baseline CI |
|---|---|---|---|---|
| spike width | random neurons | 0.880 [0.854, 0.905] | 0.762 | [+0.085, +0.152] |
| spike width | unseen sites | 0.865 [0.836, 0.893] | 0.750 | [+0.082, +0.145] |
| spike width | unseen animal | 0.847 [0.820, 0.874] | 0.744 | [+0.076, +0.127] |
| area | random neurons | 0.888 [0.843, 0.923] | 0.637 | [+0.173, +0.315] |
| area | unseen sites | 0.718 [0.648, 0.789] | 0.487 | [+0.153, +0.312] |
| area | unseen animal | 0.647 [0.587, 0.708] | 0.461 | [+0.099, +0.266] |
| single unit | random neurons | 0.803 [0.746, 0.846] | 0.589 | [+0.150, +0.275] |
| single unit | unseen sites | 0.712 [0.651, 0.773] | 0.529 | [+0.118, +0.246] |
| single unit | unseen animal | 0.336 [0.271, 0.405] | 0.324 | [-0.050, +0.072] |
| depth | random neurons | 0.517 [0.422, 0.613] | 0.166 | [+0.267, +0.437] |
| depth | unseen sites | 0.192 [0.050, 0.331] | 0.054 | [+0.041, +0.240] |
| depth | unseen animal | 0.105 [-0.041, 0.244] | -0.015 | [+0.028, +0.213] |
| area | transfer to NAT4 | 0.603 [0.518, 0.676] | 0.520 | [-0.016, +0.162] |
| single unit | transfer to NS1 | 0.438 [0.317, 0.575] | 0.482 | [-0.240, +0.197] |
| depth | transfer to NS1 | -0.122 [-0.396, 0.208] | -0.026 | [-0.452, +0.311] |
