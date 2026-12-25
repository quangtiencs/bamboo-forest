"""The interactive view of feature effects: its embedded data and page."""

from __future__ import annotations

import base64
import json
import re

import numpy as np
import pandas as pd
import pytest

import bamboo_forest
from bamboo_forest import _widget, inspection


def _decode(s):
    return np.frombuffer(base64.b64decode(s), dtype="<f4")


def _data(page: str) -> dict:
    match = re.search(r'<script type="application/json" id="[^"]+">(.*?)</script>', page, re.S)
    assert match is not None
    return json.loads(match.group(1).replace("<\\/", "</"))


@pytest.fixture(scope="module")
def result():
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame(
        {
            "income": rng.random(n) * 10,
            "age": np.where(rng.random(n) < 0.1, np.nan, rng.random(n) * 60 + 20),
            "region": rng.choice(["north", "south", "east", "</script>"], n),
        }
        | {f"noise{i}": rng.random(n) for i in range(6)}
    )
    y = df["income"] * 0.5 + (df["region"] == "south") * 2
    model = bamboo_forest.BoostRegressor(n_estimators=40).fit(df, y)
    return inspection.partial_dependence(model, df, y, n_samples=300)


def test_payload_holds_the_effects(result):
    data = _widget.payload(result)
    meta, features = data["meta"], data["features"]
    assert meta["has_target"]
    assert meta["outputs"] == ["0"]
    assert meta["n_ice"] == _widget.N_ICE
    assert len(features) == len(result) == 9
    # The 6 features whose partial dependence varies most are selected.
    order = result.importance().order()[: _widget.N_SELECTED].tolist()
    assert data["options"]["selected"] == order
    for f, e in zip(features, result, strict=True):
        o = f["outputs"][0]
        np.testing.assert_allclose(_decode(f["grid"]), e.grid, rtol=1e-6)
        np.testing.assert_allclose(_decode(o["pd"]), e.average[:, 0], rtol=1e-5, atol=1e-6)
        ice = _decode(o["ice"]).reshape(_widget.N_ICE, len(e.grid))
        np.testing.assert_array_equal(ice, e.ice[: _widget.N_ICE, :, 0].astype("<f4"))
        np.testing.assert_allclose(_decode(o["lo"]), e.band(0.8)[0], rtol=1e-6)
        np.testing.assert_allclose(
            _decode(o["chi"]), e.band(0.8, centered=True)[1], rtol=1e-5, atol=1e-6
        )
        mp = _decode(o["mp"])
        assert np.all(np.isnan(mp) == (e.counts < _widget.MIN_GROUP))
        assert o["range"] == pytest.approx(e.effect_range())
        assert o["spread"] == pytest.approx(e.heterogeneity())
        assert (o["missing"] is None) == (e.missing_count == 0)
        assert (o["ale"] is None) == (e.kind == "categorical")
    age = features[result.feature_names.index("age")]
    assert age["missing_count"] == result["age"].missing_count > 0
    plain = age["outputs"][0]["missing"]["plain"]
    assert plain["target"] is not None
    assert plain["mean"] == pytest.approx(result["age"].missing_average[0], rel=1e-6)
    region = features[result.feature_names.index("region")]
    assert region["hist"] is None
    assert "</script>" in region["labels"]


def test_page_and_notebook_view(result, tmp_path):
    path = tmp_path / "effects.html"
    page = result.to_html(path, features=["region", "age"], centered=True, title="A <b>title</b>")
    assert path.read_text(encoding="utf-8") == page
    assert page.startswith("<!DOCTYPE html>")
    assert "<title>A &lt;b&gt;title&lt;/b&gt;</title>" in page
    assert page.count("renderEffects(host,data)") == 1
    data = _data(page)
    names = result.feature_names
    assert data["options"]["selected"] == [names.index("region"), names.index("age")]
    assert data["options"]["centered"] is True
    # A category named </script> cannot end the data early.
    json_text = page.split('type="application/json"')[1].split("</script>")[0]
    assert "</" not in json_text
    first, second = result._repr_html_(), result._repr_html_()
    ids = re.findall(r'<div id="(bf-effects-[0-9a-f]+)"', first + second)
    assert len(ids) == 2
    assert ids[0] != ids[1]
    assert "Interactive feature effects need JavaScript" in first


def test_outputs_and_the_size_budget():
    rng = np.random.default_rng(1)
    X = rng.random((400, 100))
    labels = np.array([f"c{i}" for i in range(10)])[rng.integers(0, 10, 400)]
    model = bamboo_forest.RandomForestClassifier(n_estimators=5).fit(X, labels)
    r = inspection.partial_dependence(model, X, labels)
    data = _widget.payload(r)
    meta = data["meta"]
    assert data["options"]["output"] == "all"
    assert meta["all_label"] == "8 most likely classes"
    assert len(meta["all_outputs"]) == 8
    assert meta["output_labels"][3] == "probability of c3"
    # 100 features x 10 classes x 30 grid values: 33 curves fit 4 MB.
    assert meta["n_ice"] == 4_000_000 // (4 * 100 * 10 * 30)
    assert _widget.payload(r, output="c2")["options"]["output"] == 2
    assert _widget.payload(r, n_ice=3)["meta"]["n_ice"] == 3
    with pytest.raises(ValueError, match="unknown output"):
        _widget.payload(r, output="nope")
    with pytest.raises(KeyError):
        _widget.payload(r, features=["nope"])


def test_the_script_is_packaged():
    script = _widget._script()
    assert "function renderEffects(host, data)" in script
    assert "http" not in script.replace("https://", "").replace("http://", "")


def test_edge_columns_and_no_kept_curves():
    rng = np.random.default_rng(3)
    n = 300
    df = pd.DataFrame(
        {
            "const": np.full(n, 5.0),
            "neg": -rng.exponential(1, n) * (rng.random(n) < 0.5),  # at most 0
            "x": rng.random(n),
        }
    )
    model = bamboo_forest.BoostRegressor(n_estimators=20).fit(df, df["x"] + df["neg"])
    r = inspection.partial_dependence(model, df, n_ice=0)
    data = _widget.payload(r)
    assert data["meta"]["n_ice"] == 0
    feats = {f["name"]: f for f in data["features"]}
    assert all(o["ice"] is None for f in feats.values() for o in f["outputs"])
    # The histogram spans the grid, also when its top is 0.
    edges = _decode(feats["neg"]["hist"]["edges"])
    assert edges[-1] == pytest.approx(r["neg"].grid[-1])
    assert len(r["const"].grid) == 1
    assert "<!DOCTYPE html>" in r.to_html()
