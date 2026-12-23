"""Geographic features: points matched against reference layers in the core."""

import json
import pickle
import struct
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

import bamboo_forest
from bamboo_forest import BoostClassifier, RandomForestClassifier, RandomForestRegressor

UPPER = "POLYGON ((106 10, 107 11, 106 11, 106 10))"
LOWER = "POLYGON ((106 10, 107 10, 107 11, 106 10))"
RIVER = {"type": "LineString", "coordinates": [[106, 10], [107, 11]]}


def _points(rng, n=1500):
    lat = 10 + rng.random(n)
    lng = 106 + rng.random(n)
    return lat, lng, (lat - 10 > lng - 106).astype(int)


def _layers(mode=None):
    region = {"name": "district", "calcer": "region", "ids": ["upper", "lower"]}
    if mode:
        region["mode"] = mode
    return {
        "layers": [
            {**region, "geometries": [UPPER, LOWER]},
            {"name": "river", "calcer": "distance", "geometries": [RIVER]},
        ]
    }


class GeoInterface:
    """A geometry known only through ``__geo_interface__`` (as shapely provides)."""

    def __init__(self, mapping):
        self.__geo_interface__ = mapping


def _wkb_point(x, y):
    return struct.pack("<BIdd", 1, 1, x, y)


def test_region_and_distance_features(rng):
    lat, lng, y = _points(rng)
    X = {"lat": lat, "lng": lng}
    clf = BoostClassifier(
        n_estimators=30, geo_features={"home": ("lat", "lng")}, geo_processing=_layers()
    ).fit(X, y)
    assert clf._schema.feature_names == ["lat", "lng", "home:district", "home:river"]
    assert clf.n_features_in_ == 2
    assert list(clf.feature_names_in_) == ["lat", "lng"]
    assert clf.score(X, y) > 0.99
    # The region feature separates the classes on its own.
    assert np.argmax(clf.feature_importances_) == 2
    assert clf.shap_values(X).shape == (len(y), 5)


def test_nearest_line_names_its_id_within_max_distance(rng):
    # Two roads crossing the area west to east, at latitudes 10.2 and 10.8.
    roads = pd.DataFrame(
        {
            "name": ["south road", "north road"],
            "geometry": ["LINESTRING (106 10.2, 107 10.2)", "LINESTRING (106 10.8, 107 10.8)"],
        }
    )
    lat, lng, _ = _points(rng, 1000)
    y = (lat > 10.5).astype(int)
    layer = {
        "name": "road",
        "calcer": "nearest",
        "max_distance": 15_000,  # metres: about 0.135 degree of latitude
        "geometries": list(roads["geometry"]),
        "ids": list(roads["name"]),
    }
    distance = {**layer, "name": "dist", "calcer": "distance", "max_distance": None}

    def fit(layers: list[dict]) -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=5, geo_features=[("lat", "lng")], geo_processing={"layers": layers}
        ).fit({"lat": lat, "lng": lng}, y)

    two_layers = fit([layer, distance])
    clf = fit([{**layer, "calcer": ["nearest", "distance"]}])
    names = clf._schema.feature_names
    assert names == ["lat", "lng", "lat_lng:road", "lat_lng:road:distance"]
    road = next(f for f in clf._schema.features if f.name == "lat_lng:road")
    assert road.kind == "categorical"
    assert road.cardinality == 2
    # Near the north road, near the south road, halfway (beyond max_distance).
    new = {"lat": np.array([10.75, 10.25, 10.5]), "lng": np.array([106.5, 106.5, 106.5])}
    assert clf.predict(new)[:2].tolist() == [1, 0]
    shap = clf.shap_values(new)
    assert shap.shape == (3, 5, 2)
    # One layer with both calcers: the same features, the geometries stored once.
    np.testing.assert_array_equal(clf.predict_proba(new), two_layers.predict_proba(new))
    assert len(clf.to_bytes()) < len(two_layers.to_bytes())


def test_all_mode_gives_one_indicator_per_region(rng):
    lat, lng, y = _points(rng)
    clf = RandomForestClassifier(
        n_estimators=10, geo_features=[("lat", "lng")], geo_processing=_layers("all")
    ).fit({"lat": lat, "lng": lng}, y)
    assert clf._schema.feature_names[2:] == [
        "lat_lng:district=upper",
        "lat_lng:district=lower",
        "lat_lng:river",
    ]


def test_distances_are_metres_on_the_sphere(rng):
    """A forest on the distance alone recovers the haversine cross-track distance."""
    lat, lng, _ = _points(rng, 3000)
    lat0 = np.radians(lat)
    meridian = {"name": "m", "calcer": "distance", "geometries": ["LINESTRING (106 9, 106 12)"]}
    target = np.arcsin(np.cos(lat0) * np.sin(np.radians(lng - 106))) * 6_371_008.8
    reg = RandomForestRegressor(
        n_estimators=20, geo_features=[("lat", "lng")], geo_processing={"layers": [meridian]}
    ).fit({"lat": lat, "lng": lng}, target)
    assert reg.score({"lat": lat, "lng": lng}, target) > 0.999
    planar = RandomForestRegressor(
        n_estimators=20,
        geo_features=[("lat", "lng")],
        geo_processing={"crs": "planar", "layers": [meridian]},
    ).fit({"lat": lat, "lng": lng}, lng - 106)
    assert planar.score({"lat": lat, "lng": lng}, lng - 106) > 0.999


def test_point_columns_in_every_format(rng):
    lat, lng, y = _points(rng, 600)
    est = RandomForestClassifier(n_estimators=10, geo_features=["geom"], geo_processing=_layers())
    wkt = np.array(
        [f"POINT ({float(a)!r} {float(b)!r})" for a, b in zip(lng, lat, strict=True)], dtype=object
    )
    base = est.fit({"geom": wkt}, y).predict_proba({"geom": wkt})
    assert est._schema.feature_names[:2] == ["geom:lat", "geom:lng"]
    formats = {
        "wkb": [_wkb_point(a, b) for a, b in zip(lng, lat, strict=True)],
        "hex": [_wkb_point(a, b).hex() for a, b in zip(lng, lat, strict=True)],
        "geojson": [
            {"type": "Point", "coordinates": [a, b]} for a, b in zip(lng, lat, strict=True)
        ],
        "interface": [
            GeoInterface({"type": "Point", "coordinates": (a, b)})
            for a, b in zip(lng, lat, strict=True)
        ],
    }
    for name, values in formats.items():
        col = np.empty(len(values), dtype=object)
        col[:] = values
        np.testing.assert_array_equal(est.predict_proba({"geom": col}), base, err_msg=name)
    # Missing points predict through the learned missing directions.
    missing = np.array([None, "POINT EMPTY"], dtype=object)
    assert est.predict_proba({"geom": missing}).shape == (2, 2)
    with pytest.raises(ValueError, match="need point"):
        est.predict({"geom": np.array(["LINESTRING (0 0, 1 1)"], dtype=object)})


def test_layer_geometries_in_every_format(rng):
    lat, lng, y = _points(rng, 600)
    X = pd.DataFrame({"lat": lat, "lng": lng})
    upper = [[106, 10], [107, 11], [106, 11], [106, 10]]
    lower = [[106, 10], [107, 10], [107, 11], [106, 10]]

    def poly(ring):
        return {"type": "Polygon", "coordinates": [ring]}

    def wkb(ring):
        return struct.pack("<BIII", 1, 3, 1, len(ring)) + b"".join(
            struct.pack("<dd", *c) for c in ring
        )

    fc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"code": c}, "geometry": poly(r)}
            for c, r in (("upper", upper), ("lower", lower))
        ],
    }
    variants = {
        "wkt": {"geometries": [UPPER, LOWER], "ids": ["upper", "lower"]},
        "geojson": {"geometries": [poly(upper), poly(lower)], "ids": ["upper", "lower"]},
        "wkb": {"geometries": [wkb(upper), wkb(lower)], "ids": np.array(["upper", "lower"])},
        "interface": {
            "geometries": [GeoInterface(poly(upper)), GeoInterface(poly(lower))],
            "ids": ["upper", "lower"],
        },
        "collection": {"geometries": fc, "ids": "code"},
        "collection-text": {"geometries": json.dumps(fc), "ids": "code"},
    }
    probas = {}
    for name, layer in variants.items():
        processing = {"layers": [{"name": "d", "calcer": "region", **layer}]}
        clf = RandomForestClassifier(
            n_estimators=10, geo_features=[("lat", "lng")], geo_processing=processing
        ).fit(X, y)
        probas[name] = clf.predict_proba(X)
    for name, p in probas.items():
        np.testing.assert_array_equal(p, probas["wkt"], err_msg=name)


def test_shapely_and_geopandas_inputs(rng):
    shapely = pytest.importorskip("shapely")
    lat, lng, y = _points(rng, 400)
    layer = {
        "name": "d",
        "calcer": "region",
        "geometries": [shapely.from_wkt(UPPER), shapely.from_wkt(LOWER)],
    }
    points = np.array([shapely.Point(a, b) for a, b in zip(lng, lat, strict=True)], dtype=object)
    clf = RandomForestClassifier(
        n_estimators=10, geo_features=["p"], geo_processing={"layers": [layer]}
    ).fit({"p": points}, y)
    assert clf.score({"p": points}, y) > 0.99


def test_persistence_keeps_the_geometries(rng, tmp_path):
    lat, lng, y = _points(rng, 500)
    X = pl.DataFrame({"lat": lat, "lng": lng})
    clf = BoostClassifier(
        n_estimators=10, geo_features=[("lat", "lng")], geo_processing=_layers()
    ).fit(X, y)
    clf.save(tmp_path / "geo.bamboo_forest")
    back = bamboo_forest.load(tmp_path / "geo.bamboo_forest")
    assert isinstance(back, BoostClassifier)
    np.testing.assert_array_equal(back.predict_proba(X), clf.predict_proba(X))
    assert back.geo_processing["layers"][0]["geometries"] == "<stored in the model>"
    with pytest.raises(ValueError, match="pass them again"):
        back.fit(X, y)
    again = pickle.loads(pickle.dumps(clf))
    np.testing.assert_array_equal(again.predict_proba(X), clf.predict_proba(X))
    with pytest.raises(NotImplementedError, match="feature pipeline"):
        clf.to_onnx()


def test_numpy_input_by_index_and_validation_split(rng):
    lat, lng, y = _points(rng, 800)
    X = np.column_stack([rng.random(len(y)), lat, lng])
    clf = BoostClassifier(
        n_estimators=50,
        early_stopping_rounds=5,
        validation_fraction=0.2,
        geo_features=[(1, 2)],
        geo_processing=_layers(),
    ).fit(X, y)
    assert clf._schema.feature_names[3:] == ["f1_f2:district", "f1_f2:river"]
    assert clf.score(X, y) > 0.98
    with pytest.raises(ValueError, match="expecting 3 features"):
        clf.predict(X[:, :2])


def test_constraints_on_derived_features(rng):
    lat, lng, y = _points(rng, 500)
    X = {"lat": lat, "lng": lng}
    clf = BoostClassifier(
        n_estimators=10,
        geo_features={"home": ("lat", "lng")},
        geo_processing=_layers(),
        monotone_constraints={"home:river": -1},
        interaction_constraints=[["lat", "lng"], ["home:district", "home:river"]],
    ).fit(X, y)
    assert clf._core_params()["monotone_constraints"] == "0,0,0,-1"
    assert clf._core_params()["interaction_constraints"] == "0,1;2,3"


def test_invalid_specifications(rng):
    lat, lng, y = _points(rng, 50)
    X = {"lat": lat, "lng": lng, "c": np.array(["a", "b"] * 25, dtype=object)}
    cases: list[tuple[dict[str, Any], str]] = [
        ({"geo_features": [("lat", "lng")]}, "needs geo_processing"),
        ({"geo_processing": _layers()}, "needs geo_features"),
        ({"geo_features": [("lat", "nope")], "geo_processing": _layers()}, "unknown column"),
        ({"geo_features": [("lat", "c")], "geo_processing": _layers()}, "must be numerical"),
        ({"geo_features": [("lng", "lat")], "geo_processing": _layers()}, "swapped"),
        (
            {"geo_features": [("lat", "lng")], "geo_processing": {"layers": [{"calcer": "x"}]}},
            "calcer",
        ),
        (
            {
                "geo_features": [("lat", "lng")],
                "geo_processing": {"layers": [{"calcer": "region", "geometries": ["POINT (1 1)"]}]},
            },
            "need polygons",
        ),
        (
            {
                "geo_features": [("lat", "lng")],
                "geo_processing": {"layers": [{"calcer": "distance", "geometries": ["POINT (1"]}]},
            },
            "WKT",
        ),
        (
            {"geo_features": [("lat", "lng")], "geo_processing": {"layers": [], "srid": 4326}},
            "unknown keys",
        ),
        (
            {
                "geo_features": [("lat", "lng")],
                "geo_processing": {
                    "layers": [{"calcer": "distance", "max_distance": 5, "geometries": [RIVER]}]
                },
            },
            "only applies to 'nearest'",
        ),
        (
            {
                "geo_features": [("lat", "lng")],
                "geo_processing": {
                    "layers": [{"calcer": "nearest", "max_distance": -1, "geometries": [RIVER]}]
                },
            },
            "must be >= 0",
        ),
        (
            {
                "geo_features": [("lat", "lng")],
                "geo_processing": {
                    "layers": [{"calcer": ["distance", "distance"], "geometries": [RIVER]}]
                },
            },
            "repeats a calcer",
        ),
        (
            {
                "geo_features": [("lat", "lng")],
                "geo_processing": {
                    "layers": [{"calcer": ["distance", "region"], "geometries": [RIVER]}]
                },
            },
            "need polygons",
        ),
    ]
    for params, match in cases:
        with pytest.raises((ValueError, TypeError), match=match):
            RandomForestClassifier(n_estimators=2, **params).fit(X, y)


def test_text_and_geographic_features_together(rng):
    lat, lng, y = _points(rng, 400)
    notes = np.where(y == 1, "north side", "south side").astype(object)
    clf = RandomForestClassifier(
        n_estimators=5,
        text_features=["note"],
        geo_features=[("lat", "lng")],
        geo_processing=_layers(),
    ).fit({"lat": lat, "note": notes, "lng": lng}, y)
    assert clf._schema.feature_names == [
        "lat",
        "lng",
        "note:side",
        "note:north",
        "note:south",
        "lat_lng:district",
        "lat_lng:river",
    ]
    back = RandomForestClassifier.from_bytes(clf.to_bytes())
    assert isinstance(back, RandomForestClassifier)
    X = {"note": notes, "lng": lng, "lat": lat}  # columns matched by name
    np.testing.assert_array_equal(back.predict_proba(X), clf.predict_proba(X))
