"""The seven benchmark models on deepSTRF 0.1.2 classes, at four size tiers.

Each architecture has one fixed output head (not tuned per dataset):
  L (linear)            Identity, per-neuron BatchNorm gain started at the response std
  LN, NRF, WingertCNN,  ParametricDoubleExponential (sign-permitting on signed units)
  Transformer
  StateNet              Identity, output bias started at the training base rate
  ICNet                 its own softplus, decoder bias started at the base rate;
                        on signed units a linear output instead (`icnet_lin`)
"""
from __future__ import annotations

import math

import torch
from torch import nn

from deepSTRF.models.activations import ParametricDoubleExponential
from deepSTRF.models.audio import (ICNet, Linear, LinearNonlinear, NetworkReceptiveField,
                                   StateNet, Transformer, WingertCNN)

MODELS = ["linear", "linearnonlinear", "nrf", "wingertcnn", "transformer_windowed", "statenet",
          "icnet"]
WAVEFORM_MODELS = {"icnet", "icnet_lin"}
# Labels used in figures and tables.
LABELS = {"linear": "L", "linearnonlinear": "LN", "nrf": "NRF", "wingertcnn": "WingertCNN",
          "transformer_windowed": "Transformer", "statenet": "StateNet", "icnet": "ICNet",
          "icnet_lin": "ICNet"}

# Width per size tier (S < M < L < XL); see common/data.py for the tier of each unit.
TIERS = {
    "nrf": {"S": dict(n_hidden=14), "M": dict(n_hidden=20), "L": dict(n_hidden=28),
            "XL": dict(n_hidden=40)},
    "transformer_windowed": {
        "S": dict(embedding_dim=32, n_heads=4, n_layers=2, dim_feedforward=21),
        "M": dict(embedding_dim=48, n_heads=4, n_layers=2, dim_feedforward=32),
        "L": dict(embedding_dim=64, n_heads=4, n_layers=2, dim_feedforward=43),
        "XL": dict(embedding_dim=96, n_heads=4, n_layers=2, dim_feedforward=64)},
    "statenet": {"S": dict(hidden_channels=7), "M": dict(hidden_channels=10),
                 "L": dict(hidden_channels=14), "XL": dict(hidden_channels=20)},
    "wingertcnn": {
        "S": dict(block1_channels=64, block2_channels=70, dense_hidden=70),
        "M": dict(block1_channels=90, block2_channels=100, dense_hidden=100),
        "L": dict(block1_channels=128, block2_channels=140, dense_hidden=140),
        "XL": dict(block1_channels=180, block2_channels=200, dense_hidden=200)},
    "icnet": {
        "S": dict(n_filters=16, encoder_channels=48, bottleneck_channels=96),
        "M": dict(n_filters=24, encoder_channels=64, bottleneck_channels=128),
        "L": dict(n_filters=32, encoder_channels=96, bottleneck_channels=192),
        "XL": dict(n_filters=48, encoder_channels=128, bottleneck_channels=256)},
}
ICNET_LAYERS = 5

# Training recipe per model: loss, learning rate, folded-L1 weight, output init.
RECIPE = {
    "linear":               dict(loss="mse", lr=1e-3, l1=0.01),
    "linearnonlinear":      dict(loss="mse", lr=1e-3, l1=0.01, two_stage=True),
    "nrf":                  dict(loss="mse", lr=1e-3, l1=0.01),
    "wingertcnn":           dict(loss="mse", lr=1e-3, l1=None),
    "transformer_windowed": dict(loss="mse", lr=1e-3, l1=None),
    "statenet":             dict(loss="mse", lr=1e-3, l1=None),
    "icnet":                dict(loss="poisson", lr=4e-4, l1=None),
    "icnet_lin":            dict(loss="mse", lr=4e-4, l1=None),
}


def model_for(unit: str, model: str) -> str:
    """ICNet's softplus output cannot fit signed targets: those units use a linear output."""
    from common.data import UNITS
    info = UNITS.get(unit)                  # scaling units outside the benchmark table are unsigned
    return "icnet_lin" if model == "icnet" and info is not None and info.signed else model


def window_bins(dt_ms: float) -> int:
    """Stateless models see a fixed 250 ms of input."""
    return max(1, round(250.0 / dt_ms))


def statenet_encoder(F: int) -> dict:
    """StateNet's locally connected encoder from the band count: stride = round(F / 12),
    kernel = 2 * stride + 1 (reproduces the published NS1, NAT4, AA1, Wehr, Asari configs)."""
    s = max(1, round(F / 12))
    return dict(kernel_size=min(2 * s + 1, F), stride=s)


def _prime_factors(n: int) -> list[int]:
    f, d = [], 2
    while d * d <= n:
        while n % d == 0:
            f.append(d)
            n //= d
        d += 1
    return f + ([n] if n > 1 else [])


def balanced_strides(total: int, n_layers: int) -> list[int]:
    """ICNet encoder strides whose product is the audio samples per time bin, spread as evenly
    as possible (largest prime factor first into the smallest slot), largest stride first."""
    strides = [1] * n_layers
    for p in sorted(_prime_factors(int(total)), reverse=True):
        i = min(range(n_layers), key=lambda j: strides[j])
        strides[i] *= p
    return sorted(strides, reverse=True)


def build(model: str, tier: str, F: int, N: int, dt_ms: float, signed: bool,
          audio_fs: int | None = None, head_bn: bool = False) -> nn.Module:
    """One benchmark model. `F`: frequency bands, `N`: neurons, `dt_ms`: time step."""
    if model == "icnet" and signed:
        raise ValueError("ICNet's softplus output cannot fit signed targets: use icnet_lin")
    T = window_bins(dt_ms)
    dexp = lambda: ParametricDoubleExponential(N, non_negative_output=not signed)
    if model == "linear":
        m = Linear(n_frequency_bands=F, temporal_window_size=T, out_neurons=N,
                   output_activation=nn.Identity())
    elif model == "linearnonlinear":
        m = LinearNonlinear(n_frequency_bands=F, temporal_window_size=T, out_neurons=N,
                            output_activation=dexp())
    elif model == "nrf":
        m = NetworkReceptiveField(n_frequency_bands=F, temporal_window_size=T, out_neurons=N,
                                  output_activation=dexp(), **TIERS["nrf"][tier])
    elif model == "transformer_windowed":
        m = Transformer(n_frequency_bands=F, attention="windowed", temporal_window_size=T,
                        freq_patch_size=F, time_patch_size=1, out_neurons=N,
                        output_activation=dexp(), **TIERS["transformer_windowed"][tier])
    elif model == "statenet":
        m = StateNet(n_frequency_bands=F, connectivity="LC", rnn_type="GRU", out_neurons=N,
                     output_activation=nn.Identity(), **statenet_encoder(F),
                     **TIERS["statenet"][tier])
    elif model == "wingertcnn":
        m = WingertCNN(n_frequency_bands=F, out_neurons=N, output_activation=dexp(),
                       **TIERS["wingertcnn"][tier])
    elif model in ("icnet", "icnet_lin"):
        if audio_fs is None:
            raise ValueError("ICNet needs audio_fs")
        strides = balanced_strides(round(audio_fs * dt_ms / 1000), ICNET_LAYERS)
        extra = dict(non_negative_output=False, init_rate=None) if model == "icnet_lin" else {}
        m = ICNet(audio_fs=audio_fs, out_neurons=N, dt_ms=dt_ms, n_encoder_layers=ICNET_LAYERS,
                  encoder_strides=strides, **TIERS["icnet"][tier], **extra)
    else:
        raise ValueError(f"unknown model {model!r}; models are {MODELS + ['icnet_lin']}")
    if head_bn:
        # gosselin_ephys WingertCNN only: a per-neuron BatchNorm before the head keeps each
        # neuron's drive inside the double exponential's range (without it many heads go flat)
        if model != "wingertcnn":
            raise ValueError("head_bn is defined for WingertCNN only")
        m.dense_to_cells = nn.Sequential(m.dense_to_cells, nn.BatchNorm1d(N))
    return m


def _inv_softplus(y: float) -> float:
    y = max(float(y), 1e-6)
    return math.log(math.expm1(y)) if y < 20 else y


def init_output(m: nn.Module, model: str, base_rate: float, resp_std: float,
                signed: bool) -> None:
    """Start the output at the data's scale (training responses only).

    L: BatchNorm gain = std of the training PSTHs. StateNet: output bias = mean training
    response. ICNet: decoder bias so that its softplus outputs that mean. Signed units keep
    the default init (their targets are already near zero mean)."""
    with torch.no_grad():
        if model == "linear":
            m.readout.bn.weight.fill_(resp_std)
        if signed:
            return
        if model == "statenet":
            m.readout.fc.bias.fill_(base_rate)
        elif model == "icnet":
            m.decoder.bias.fill_(_inv_softplus(base_rate))


class _Chunked(nn.Module):
    """Train-time only: cut each sequence into `n` consecutive pieces stacked along the batch
    (shorter recurrences, state reset at each cut). Used for StateNet on Wingert."""
    def __init__(self, model: nn.Module, n: int):
        super().__init__()
        self.model, self.n = model, n

    def forward(self, x):
        B, C, F, T = x.shape
        pad = (-T) % self.n
        x = nn.functional.pad(x, (0, pad))
        Tc = (T + pad) // self.n
        xc = x.reshape(B, C, F, self.n, Tc).permute(0, 3, 1, 2, 4).reshape(B * self.n, C, F, Tc)
        y = self.model(xc)
        N = y.shape[1]
        y = y.reshape(B, self.n, N, 1, Tc).permute(0, 2, 3, 1, 4).reshape(B, N, 1, self.n * Tc)
        return y[..., :T]


def chunked(m: nn.Module, n: int) -> nn.Module:
    return m if n <= 1 else _Chunked(m, n)
