"""Geographic features: ``geo_features`` / ``geo_processing`` to a core pipeline.

Only data adaptation happens here (resolving columns, converting geometries to
WKB / GeoJSON / WKT text); parsing, containment and distances are computed by the
core (``bamboo_forest_core::features``), which stores the geometries in the model.
Geometries are accepted as shapely (or any ``__geo_interface__``) objects, WKB
bytes, WKT / hex WKB / GeoJSON strings, GeoJSON mappings, GeoSeries /
GeoDataFrames and GeoJSON ``FeatureCollection``s; nothing is imported.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

#: Keys of ``geo_processing`` and of one layer.
_PROCESSING_KEYS = {"crs", "layers"}
_LAYER_KEYS = {"name", "calcer", "mode", "geometries", "ids", "max_distance"}
#: Marker stored in saved metadata instead of the geometries (kept in the model).
STORED = "<stored in the model>"


@dataclass
class GeoPoint:
    """A point input: a point-geometry column, or a latitude and a longitude column."""

    name: str
    column: str | None = None
    lat: str | None = None
    lng: str | None = None


@dataclass
class Layer:
    """A normalised layer: JSON-ready geometries and the region labels."""

    name: str
    calcers: list[str]
    mode: str | None
    geometries: list[Any]
    ids: list[str] | None
    max_distance: float | None = None


def _column_name(spec: Any, names: list[str]) -> str:
    """Name of a column given by name or position."""
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        if not 0 <= int(spec) < len(names):
            raise ValueError(f"geo_features: no column at index {spec}")
        return names[int(spec)]
    name = str(spec)
    if name not in names:
        raise ValueError(f"geo_features: unknown column {spec!r}")
    return name


def parse_points(geo_features: Any, names: list[str]) -> list[GeoPoint]:
    """Resolve ``geo_features`` against the input column names.

    Accepted: a list whose items are a point-geometry column (name or index) or a
    ``(lat, lng)`` pair of columns, or a mapping from point names to such items.
    A geometry column names its point; a pair is named ``"{lat}_{lng}"``.
    """
    if geo_features is None:
        return []
    if isinstance(geo_features, (str, bytes)) or not isinstance(geo_features, (Mapping, Sequence)):
        raise TypeError("geo_features must be a list or a mapping of point names to columns")
    items = (
        list(geo_features.items())
        if isinstance(geo_features, Mapping)
        else [(None, v) for v in geo_features]
    )
    points: list[GeoPoint] = []
    for key, item in items:
        if isinstance(item, (list, tuple)):
            if len(item) != 2:
                raise ValueError(f"geo_features: expected a (lat, lng) pair, got {item!r}")
            lat, lng = (_column_name(c, names) for c in item)
            points.append(
                GeoPoint(str(key) if key is not None else f"{lat}_{lng}", lat=lat, lng=lng)
            )
        else:
            col = _column_name(item, names)
            points.append(GeoPoint(str(key) if key is not None else col, column=col))
    seen: set[str] = set()
    for p in points:
        if p.name in seen:
            raise ValueError(f"geo_features: duplicate point name {p.name!r}")
        seen.add(p.name)
    return points


def _geometry(g: Any) -> Any:
    """One geometry as a JSON value the core reads (hex WKB, text or GeoJSON)."""
    if isinstance(g, str):
        return g
    if isinstance(g, (bytes, bytearray, memoryview)):
        return bytes(g).hex()
    if isinstance(g, Mapping):
        return dict(g)
    wkb = getattr(g, "wkb", None)
    if isinstance(wkb, bytes):
        return wkb.hex()
    interface = getattr(g, "__geo_interface__", None)
    if interface is not None:
        return json.loads(json.dumps(interface))
    raise TypeError(
        f"unsupported geometry {type(g).__name__}: expected a shapely geometry, WKB bytes, "
        "a WKT / hex WKB / GeoJSON string or a GeoJSON mapping"
    )


def _feature_collection(fc: Mapping[str, Any], ids: Any) -> tuple[list[Any], list[Any] | None]:
    features = fc.get("features")
    if not isinstance(features, list):
        raise ValueError("geo_processing: FeatureCollection without 'features'")
    geometries = [f.get("geometry") for f in features]
    if ids is None or not isinstance(ids, str):
        return geometries, ids
    values = []
    for i, f in enumerate(features):
        v = (f.get("properties") or {}).get(ids, f.get(ids) if ids == "id" else None)
        if v is None:
            raise ValueError(f"geo_processing: feature {i} has no property {ids!r}")
        values.append(v)
    return geometries, values


def _layer(spec: Any, position: int) -> Layer:
    if not isinstance(spec, Mapping):
        raise TypeError("geo_processing: every layer must be a mapping")
    unknown = set(spec) - _LAYER_KEYS
    if unknown:
        raise ValueError(f"geo_processing: unknown layer keys {sorted(unknown)}")
    name = str(spec.get("name", f"layer{position}"))
    calcer = spec.get("calcer")
    calcers = [calcer] if isinstance(calcer, str) else list(calcer or [])
    if not calcers or any(c not in ("region", "nearest", "distance") for c in calcers):
        raise ValueError(
            f"geo_processing: layer {name!r} needs calcer 'region', 'nearest' or 'distance', "
            "or a list of them"
        )
    if len(set(calcers)) != len(calcers):
        raise ValueError(f"geo_processing: layer {name!r} repeats a calcer")
    mode = spec.get("mode")
    if "region" in calcers and mode not in (None, "first", "all"):
        raise ValueError(f"geo_processing: layer {name!r}: mode must be 'first' or 'all'")
    if "region" not in calcers and mode is not None:
        raise ValueError(f"geo_processing: layer {name!r}: 'mode' only applies to regions")
    max_distance = spec.get("max_distance")
    if max_distance is not None:
        if "nearest" not in calcers:
            raise ValueError(
                f"geo_processing: layer {name!r}: 'max_distance' only applies to 'nearest'"
            )
        max_distance = float(max_distance)
        if not max_distance >= 0:
            raise ValueError(f"geo_processing: layer {name!r}: 'max_distance' must be >= 0")
    raw = spec.get("geometries")
    if raw is None or (isinstance(raw, str) and raw == STORED):
        raise ValueError(
            f"geo_processing: layer {name!r} has no geometries (a loaded model keeps its "
            "geometries inside the model: pass them again to refit)"
        )
    ids = spec.get("ids")
    if isinstance(raw, str) and raw.lstrip().startswith("{"):
        raw = json.loads(raw)
    if isinstance(raw, Mapping) and raw.get("type") == "FeatureCollection":
        geometries, ids = _feature_collection(raw, ids)
    elif hasattr(raw, "geometry") and hasattr(raw, "columns"):  # GeoDataFrame
        if isinstance(ids, str):
            ids = list(raw[ids])
        geometries = list(raw.geometry)
    else:
        if isinstance(ids, str):
            raise ValueError(
                f"geo_processing: layer {name!r}: ids given by name need a GeoDataFrame "
                "or a FeatureCollection"
            )
        geometries = list(raw)
    if not geometries:
        raise ValueError(f"geo_processing: layer {name!r} has no geometry")
    if any(g is None or (isinstance(g, float) and math.isnan(g)) for g in geometries):
        raise ValueError(f"geo_processing: layer {name!r} has a missing geometry")
    labels: list[str] | None = None
    if ids is not None:
        labels = [str(v.item() if isinstance(v, np.generic) else v) for v in ids]
        if len(labels) != len(geometries):
            raise ValueError(
                f"geo_processing: layer {name!r} has {len(labels)} ids for "
                f"{len(geometries)} geometries"
            )
        if calcers == ["distance"]:
            labels = None  # distances ignore region labels
    return Layer(name, calcers, mode, [_geometry(g) for g in geometries], labels, max_distance)


def parse_layers(geo_processing: Any) -> tuple[str, list[Layer]]:
    """Normalise ``geo_processing`` into ``(crs, layers)``."""
    if not isinstance(geo_processing, Mapping):
        raise TypeError("geo_processing must be a mapping with 'layers' (and optionally 'crs')")
    unknown = set(geo_processing) - _PROCESSING_KEYS
    if unknown:
        raise ValueError(f"geo_processing: unknown keys {sorted(unknown)}")
    crs = geo_processing.get("crs") or "wgs84"
    if crs not in ("wgs84", "planar"):
        raise ValueError("geo_processing: crs must be 'wgs84' or 'planar'")
    layers = [_layer(spec, i) for i, spec in enumerate(geo_processing.get("layers") or [])]
    if not layers:
        raise ValueError("geo_processing needs at least one layer")
    if len({layer.name for layer in layers}) != len(layers):
        raise ValueError("geo_processing: duplicate layer names")
    return crs, layers


def geo_section(
    crs: str, points: list[tuple[str, int, int]], layers: list[Layer]
) -> dict[str, Any]:
    """Build the core's ``geo`` section; ``points`` are ``(name, lat, lng)`` columns."""
    return {
        "crs": crs,
        "points": [{"name": n, "lat": lat, "lng": lng} for n, lat, lng in points],
        "layers": [
            {
                "name": layer.name,
                "calcer": layer.calcers,
                "mode": layer.mode,
                "geometries": layer.geometries,
                "ids": layer.ids,
                "max_distance": layer.max_distance,
            }
            for layer in layers
        ],
    }


def stored_processing(geo_processing: Any) -> Any:
    """``geo_processing`` for saved metadata: geometries and ids stay in the model."""
    if not isinstance(geo_processing, Mapping):
        return geo_processing
    layers = [
        {k: (STORED if k == "geometries" else v) for k, v in layer.items() if k != "ids"}
        for layer in geo_processing.get("layers") or []
        if isinstance(layer, Mapping)
    ]
    return {**{k: v for k, v in geo_processing.items() if k != "layers"}, "layers": layers}


def point_matrix(values: list[Any]) -> np.ndarray:
    """``(n, 2)`` float64 ``[x, y]`` (longitude, latitude) of point geometries.

    Missing values and empty points give NaN; text and WKB are parsed by the core.
    """
    from bamboo_forest import _core

    out = np.full((len(values), 2), np.nan)
    pending: list[Any] = []
    rows: list[int] = []
    for i, v in enumerate(values):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            continue
        if isinstance(v, (str, bytes)):
            pending.append(v)
        elif isinstance(v, (bytearray, memoryview)):
            pending.append(bytes(v))
        elif isinstance(v, Mapping):
            pending.append(json.dumps(v))
        elif hasattr(v, "__geo_interface__"):
            gi = v.__geo_interface__
            coords = gi.get("coordinates")
            if gi.get("type") != "Point":
                raise ValueError(f"row {i}: geographic features need points, got {gi.get('type')}")
            if coords:
                out[i] = coords[:2]
            continue
        else:
            raise TypeError(f"row {i}: unsupported point {type(v).__name__}")
        rows.append(i)
    if pending:
        out[rows] = _core.point_coordinates(pending)
    return out
