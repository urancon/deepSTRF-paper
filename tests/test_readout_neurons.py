import os

import numpy as np
import pandas as pd
import pytest

from readout import neurons


def _base():
    return pd.DataFrame(dict(dataset=["wingert", "wingert", "ns1", "nat4", "espejo"],
                             cell_id=["CLT050c-007-1", "PRN010a-002-2", "exp57_L4x8/P06-SH_En_C.Lsh3/cluster.05.data",
                                      "ARM029a-04-1", "AMT003c-11-1"],
                             area=["A1", "A1", "A1", "PEG", ""]))


def _cell_list():
    return pd.DataFrame(dict(cellid=["PRN010a-002-2", "CLT050c-007-1"], siteid=["PRN010a", "CLT050c"],
                             area=["A1", "PEG"], depth=[-120.0, 280.0], iso=[40.0, 95.0], sw=[0.35, 0.2]))


NS1 = [dict(cell_id="exp57_L4x8/P06-SH_En_C.Lsh3/cluster.05.data", depth_um=-5, single_t="Yes")]


def test_labels_join_on_cell_id():
    a = neurons.add_labels(_base(), _cell_list(), NS1)
    b = neurons.add_labels(_base(), _cell_list().iloc[::-1].reset_index(drop=True), NS1)
    pd.testing.assert_frame_equal(a, b)
    w = a.set_index("cell_id")
    assert w.loc["CLT050c-007-1", "area"] == "PEG" and w.loc["CLT050c-007-1", "single"] == 1.0
    assert w.loc["PRN010a-002-2", "depth"] == -120.0 and w.loc["PRN010a-002-2", "single"] == 0.0
    assert np.isnan(w.loc["ARM029a-04-1", "sw"]) and w.loc["ARM029a-04-1", "area"] == "PEG"


def test_narrow_threshold():
    w = neurons.add_labels(_base(), _cell_list(), NS1).set_index("cell_id")
    assert w.loc["PRN010a-002-2", "narrow"] == 0.0 and w.loc["CLT050c-007-1", "narrow"] == 1.0   # sw < 0.35


def test_ns1_labels():
    r = neurons.add_labels(_base(), _cell_list(), NS1).set_index("cell_id").loc[NS1[0]["cell_id"]]
    assert np.isnan(r["depth_um"]) and r["single_t"] == "Yes"          # negative depth = unknown


def test_site_and_animal_rules():
    t = neurons.add_labels(_base(), _cell_list(), NS1).set_index("cell_id")
    assert tuple(t.loc["exp57_L4x8/P06-SH_En_C.Lsh3/cluster.05.data", ["site", "animal"]]) == \
        ("P06-SH_En_C.Lsh3", "exp57_L4x8")
    assert tuple(t.loc["ARM029a-04-1", ["site", "animal"]]) == ("ARM029a", "ARM")
    assert tuple(t.loc["CLT050c-007-1", ["site", "animal"]]) == ("CLT050c", "CLT")


def test_missing_cell_raises():
    cl = _cell_list().iloc[:1]
    with pytest.raises(KeyError, match="CLT050c-007-1"):
        neurons.add_labels(_base(), cl, NS1)


PAPER_RUN = os.environ.get("READOUT_PAPER_RUN")           # the converted paper checkpoint folder


@pytest.mark.data
@pytest.mark.slow
@pytest.mark.skipif(not PAPER_RUN, reason="set READOUT_PAPER_RUN to the converted paper run")
def test_paper_checkpoint_scores():
    import json
    from common import joint
    j = joint.build("joint4", 0)
    t = neurons.scores(PAPER_RUN, j, device="cpu")
    ref = json.load(open(os.environ["READOUT_PAPER_RESCORED"]))["neurons"]
    for d in ("nat4", "espejo", "ns1", "wingert"):
        got = t[t.dataset == d]
        want = np.array([r["raw_cc"] for r in ref[d]], float)
        assert list(got.cell_id) == [r["cell_id"] for r in ref[d]]
        np.testing.assert_allclose(got.raw_cc.to_numpy(), want, atol=1e-4, equal_nan=True)
