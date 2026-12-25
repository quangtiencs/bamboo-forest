"""Interactive HTML view of feature effects (no dependency, works offline).

The page is one ``<div>`` with the data as JSON and a self-contained script
(``_static/effects.js``) that draws it as SVG in a shadow root: a searchable
feature list, toggles for every curve, the output, centring, a shared scale
and tooltips. Notebooks show it through ``PartialDependence._repr_html_``;
``PartialDependence.to_html`` writes it as a standalone page.
"""

from __future__ import annotations

import base64
import html
import json
import uuid
from functools import cache
from importlib import resources
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from bamboo_forest.inspection import FeatureEffect, PartialDependence

#: Rows sampled for ICE curves, before the size budget below.
N_ICE = 50
#: Most bytes of ICE curves embedded in a page (fewer curves past it).
ICE_BUDGET = 4_000_000
#: Features selected when the view opens.
N_SELECTED = 6
#: Fewest rows of a group whose mean prediction and target are shown.
MIN_GROUP = 5
#: Colours of the outputs drawn together (as in bamboo_forest.plotting).
OUTPUT_COLORS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#8e44ad",
    "#616161",
)


@cache
def _script() -> str:
    return (resources.files("bamboo_forest") / "_static" / "effects.js").read_text("utf-8")


def _f32(a: Any) -> str | None:
    """Base64 of little-endian float32 values (NaN kept), ``None`` for ``None``."""
    if a is None:
        return None
    return base64.b64encode(np.asarray(a, dtype="<f4").tobytes()).decode("ascii")


def _value(v: Any) -> float | None:
    v = float(v)
    return v if np.isfinite(v) else None


def _output(e: FeatureEffect, o: int, n_pick: int, importance: float) -> dict[str, Any]:
    lo, hi = e.band(0.8, o)
    clo, chi = e.band(0.8, o, centered=True)
    enough = e.counts >= MIN_GROUP
    mp = np.where(enough, e.mean_prediction[:, o], np.nan)
    mt = None if e.mean_target is None else np.where(enough, e.mean_target[:, o], np.nan)
    missing = None
    if e.missing_count > 0:
        mlo, mhi = e.missing_band(0.8, o)
        cmlo, cmhi = e.missing_band(0.8, o, centered=True)
        # Mean of (missing - first grid value) is the difference of the means.
        cmean = e.missing_average[o] - e.average[0, o]
        few = e.missing_count < MIN_GROUP
        target = None if e.missing_target is None or few else _value(e.missing_target[o])
        pred = None if few else _value(e.missing_prediction[o])
        missing = {
            "plain": {
                "mean": _value(e.missing_average[o]),
                "lo": _value(mlo),
                "hi": _value(mhi),
                "pred": pred,
                "target": target,
            },
            "centered": {
                "mean": _value(cmean),
                "lo": _value(cmlo),
                "hi": _value(cmhi),
                "pred": None,
                "target": None,
            },
        }
    return {
        "pd": _f32(e.average[:, o]),
        "ale": None if e.ale is None else _f32(e.ale[:, o]),
        "lo": _f32(lo),
        "hi": _f32(hi),
        "clo": _f32(clo),
        "chi": _f32(chi),
        "mp": _f32(mp),
        "mt": _f32(mt),
        "ice": _f32(e.ice[:n_pick, :, o]) if n_pick else None,
        "missing": missing,
        "importance": float(importance),
        "range": e.effect_range(o),
        "spread": e.heterogeneity(o),
    }


def _feature(
    e: FeatureEffect, outputs: range, n_pick: int, importances: list[np.ndarray], j: int
) -> dict[str, Any]:
    hist = None
    if e.kind == "numerical":
        known = e.values[np.isfinite(e.values)]
        lo, hi = float(e.grid[0]), float(e.grid[-1])
        bins = min(40, max(len(e.grid), 10))
        counts, edges = np.histogram(np.clip(known, lo, hi), bins=bins, range=(lo, hi))
        hist = {"edges": _f32(edges), "counts": _f32(counts)}
    return {
        "name": e.feature,
        "kind": e.kind,
        "grid": _f32(e.grid),
        "labels": e.grid_labels(),
        "counts": _f32(e.counts),
        "hist": hist,
        "missing_count": int(e.missing_count),
        "missing_share": e.missing_count / max(len(e.values), 1),
        "outputs": [_output(e, o, n_pick, importances[o][j]) for o in outputs],
    }


def payload(
    result: PartialDependence,
    *,
    features: Any = None,
    output: Any = None,
    centered: bool = False,
    n_ice: int | None = None,
    height: str | None = None,
) -> dict[str, Any]:
    """Build the data the script draws: every feature of ``result``, compactly encoded."""
    k = result.predictions.shape[1]
    kept = len(result.ice_rows)
    n_features = max(len(result), 1)
    grid = max((len(e.grid) for e in result), default=1)
    if n_ice is None:
        n_ice = min(N_ICE, ICE_BUDGET // (4 * n_features * k * grid))
    # The kept curves are a random sample of the rows: take the first ones.
    n_ice = max(0, min(int(n_ice), kept))
    importances = [result.importance(o).importances_mean for o in range(k)]
    classes = result.metadata.get("response") == "predict" and result.output_names is not None
    many = classes and k > 2
    likely = np.argsort(-result.predictions.mean(axis=0), kind="stable")[: len(OUTPUT_COLORS)]
    all_outputs = sorted(likely.tolist()) if many else list(range(k))
    if output is None:
        chosen: Any = "all" if many else result.output_index(None)
    elif output == "all":
        chosen = "all"
    else:
        chosen = result.output_index(output)
    if features is None:
        score = sum(importances[o] for o in (all_outputs if chosen == "all" else [chosen]))
        order = np.argsort(-np.asarray(score), kind="stable")
        selected = order[:N_SELECTED].tolist()
    else:
        names = result.feature_names
        wanted = [features] if isinstance(features, (str, int)) else list(features)
        selected = [names.index(result[f].feature) for f in wanted]
    label = result.metadata.get("label", "prediction")
    names = result.output_names
    output_names = [str(o) for o in (range(k) if names is None else names)]
    output_labels = [
        f"{label} of {name}" if classes else (label if k == 1 else f"{label}, output {name}")
        for name in output_names
    ]
    kind, plural = ("class", "classes") if classes else ("output", "outputs")
    shown = len(all_outputs)
    return {
        "meta": {
            "title": result.metadata.get("title", "Feature effects"),
            "subtitle": result.metadata.get("subtitle", ""),
            "outputs": output_names,
            "output_labels": output_labels,
            "output_kind": kind,
            "output_colors": list(OUTPUT_COLORS),
            "all_outputs": all_outputs,
            "can_all": k > 1,
            "all_label": f"all {plural}" if shown == k else f"{shown} most likely {plural}",
            "label": label,
            "has_target": bool(result.metadata.get("has_target")),
            "n_ice": n_ice,
        },
        "options": {
            "selected": selected,
            "output": chosen,
            "centered": bool(centered),
            "n_ice": n_ice,
            "height": height,
        },
        "features": [
            _feature(e, range(k), n_ice, importances, j) for j, e in enumerate(result.effects)
        ],
    }


def widget_html(result: PartialDependence, *, height: str = "680px", **options: Any) -> str:
    """Return one ``<div>`` and its script, for a notebook cell or a page."""
    data = json.dumps(payload(result, height=height, **options), separators=(",", ":"))
    data = data.replace("</", "<\\/")  # never closes the script element
    uid = f"bf-effects-{uuid.uuid4().hex[:12]}"
    fallback = (
        "Interactive feature effects need JavaScript: run the notebook, open the page "
        "in a browser, or draw them with bamboo_forest.plotting.plot_partial_dependence_grid."
    )
    return (
        f'<div id="{uid}" style="min-height:40px">{html.escape(fallback)}</div>'
        f'<script type="application/json" id="{uid}-data">{data}</script>'
        f"<script>(function(){{{_script()}\n"
        f'var host=document.getElementById("{uid}");'
        f'var data=JSON.parse(document.getElementById("{uid}-data").textContent);'
        f"renderEffects(host,data);}})();</script>"
    )


def page_html(result: PartialDependence, *, title: str | None = None, **options: Any) -> str:
    """Return a standalone HTML page holding the view."""
    head = html.escape(title or result.metadata.get("title", "Feature effects"))
    body = widget_html(result, height="calc(100vh - 24px)", **options)
    return (
        "<!DOCTYPE html>\n"
        f'<html lang="en"><head><meta charset="utf-8"><title>{head}</title>'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<style>body{margin:12px;background:Canvas;color-scheme:light dark}</style>"
        f"</head><body>{body}</body></html>\n"
    )
