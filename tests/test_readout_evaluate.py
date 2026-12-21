import json

import numpy as np
import pandas as pd
import pytest

from readout import evaluate


def test_refuses_smoke_runs(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(dict(smoke=True, max_epochs=None)))
    with pytest.raises(SystemExit, match="smoke"):
        evaluate.check_run(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(smoke=False, max_epochs=3)))
    with pytest.raises(SystemExit, match="max_epochs"):
        evaluate.check_run(tmp_path)


def test_tables_from_fake_parts(tmp_path):
    t = pd.DataFrame(dict(dataset=["nat4", "wingert"], cell_id=["a", "b"], rate=[1.0, np.nan]))
    strfs = np.zeros((2, 32, 25))
    evaluate.write_tables(tmp_path, t, np.array([[0.0, 1.0], [2.0, 3.0]]), strfs, ["b"], np.arange(32.0),
                          {"within": {}}, {"x": 1})
    got = pd.read_csv(tmp_path / "neurons.csv.gz")
    assert list(got.columns[-2:]) == ["map_x", "map_y"] and np.isnan(got.rate[1])
    icons = json.load(open(tmp_path / "icon_strfs.json"))
    assert list(icons["strf"]) == ["b"] and np.array(icons["strf"]["b"]).shape == (32, 25)
    assert json.load(open(tmp_path / "decode.json")) == {"within": {}}
    assert json.load(open(tmp_path / "text_numbers.json")) == {"x": 1}
