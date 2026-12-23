"""Conversion of user data into core columns, without copying when possible.

Supported inputs: 2-D numpy arrays, pandas and polars DataFrames, mappings of column
name to array (a 2-D array value is a *vector* feature, expanded into one numerical
feature per dimension), and any table implementing the Arrow PyCapsule interface
(``__arrow_c_stream__`` / ``__arrow_c_array__``: pyarrow, polars, ...). pandas and
polars are never imported: objects are recognised by duck typing. Arrow tables are read
by the extension (``_core.arrow_columns``) into a mapping of numpy arrays (zero-copy
views of numerical columns without nulls) and lists of strings; that mapping is cached
for the table's lifetime.

Text columns (opt-in through ``text_features``) are passed to the core as text: its
feature pipeline tokenises them and derives one 0/1 feature per frequent token ("the
text contains token t"). Models saved before that tokenised in Python (schema
features with a ``token``); :func:`to_core_columns` still serves them.

Point-geometry columns listed in ``geo_features`` become two numerical features,
``column:lat`` and ``column:lng``; the features the core derives from points (see
:mod:`bamboo_forest._geo`) are recorded in the schema as ``derived`` features, which the
caller does not pass.

Numerical columns of dtype float32/float64/int32/int64/uint8 (and bool, viewed as
uint8) are passed to the core as strided views of the caller's memory. Categorical
columns given as strings are encoded with a vocabulary learned at fit time.
"""

from __future__ import annotations

import math
import re
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

Kind = Literal["numerical", "categorical"]
#: ``(name, kind, values, cardinality)``: kind ``numerical`` / ``categorical`` (a 1-D
#: array) or ``text`` (a list of ``str`` / ``None``).
CoreColumn = tuple[str, str, Any, int]

_ZERO_COPY_DTYPES = (np.float32, np.float64, np.int32, np.int64, np.uint8)


@dataclass
class FeatureInfo:
    """How one core feature is produced from the input."""

    name: str
    kind: Kind
    source: str
    vector_index: int | None = None
    categories: list[Any] | None = None
    cardinality: int = 0
    token: str | None = None
    #: Coordinate ("x" = longitude, "y" = latitude) of a point-geometry column.
    coord: str | None = None
    #: Computed by the core's feature pipeline from other features.
    derived: bool = False


@dataclass
class Schema:
    """Feature layout learned at fit time and reused at prediction time."""

    input_kind: str
    features: list[FeatureInfo] = field(default_factory=list)
    #: Text columns, passed to the core as text (not features themselves).
    texts: list[str] = field(default_factory=list)
    #: Input columns in order (``None`` in schemas saved before text columns).
    inputs: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation."""
        return {
            "input_kind": self.input_kind,
            "features": [asdict(f) for f in self.features],
            "texts": self.texts,
            "inputs": self.inputs,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Schema:
        """Inverse of :meth:`to_dict`."""
        return cls(
            d["input_kind"],
            [FeatureInfo(**f) for f in d["features"]],
            d.get("texts", []),
            d.get("inputs"),
        )

    @property
    def feature_names(self) -> list[str]:
        """Names of the core features."""
        return [f.name for f in self.features]

    @property
    def sources(self) -> list[str]:
        """Input columns, in order (derived features excluded)."""
        if self.inputs is not None:
            return list(self.inputs)
        return list(dict.fromkeys(f.source for f in self.features if not f.derived))


def _module_root(obj: object) -> str:
    return type(obj).__module__.split(".")[0]


def input_kind(x: Any) -> str:
    """Classify an input container."""
    root = _module_root(x)
    if root == "pandas" and hasattr(x, "columns"):
        return "pandas"
    if root == "polars" and hasattr(x, "columns"):
        return "polars"
    if isinstance(x, Mapping):
        return "mapping"
    if not isinstance(x, np.ndarray) and (
        hasattr(x, "__arrow_c_stream__") or hasattr(x, "__arrow_c_array__")
    ):
        return "arrow"
    return "numpy"


# id(table) -> (weak reference, columns); entries leave with their table.
_ARROW_CACHE: dict[int, tuple[weakref.ref[Any], dict[str, Any]]] = {}
# The last table that cannot be weakly referenced (read again otherwise).
_ARROW_LAST: list[tuple[Any, dict[str, Any]]] = []


def arrow_columns(x: Any) -> dict[str, Any]:
    """Columns of an Arrow table: numpy arrays, and object arrays for strings."""
    hit = _ARROW_CACHE.get(id(x))
    if hit is not None and hit[0]() is x:
        return hit[1]
    if _ARROW_LAST and _ARROW_LAST[0][0] is x:
        return _ARROW_LAST[0][1]
    from bamboo_forest import _core

    columns: dict[str, Any] = {}
    for name, values in _core.arrow_columns(x):
        if name in columns:
            raise ValueError(f"duplicate column name {name!r} in the Arrow table")
        if isinstance(values, list):
            arr = np.empty(len(values), dtype=object)
            arr[:] = values
            values = arr
        columns[name] = values
    try:
        key = id(x)
        _ARROW_CACHE[key] = (weakref.ref(x), columns)
        weakref.finalize(x, _ARROW_CACHE.pop, key, None)
    except TypeError:
        _ARROW_LAST[:] = [(x, columns)]
    return columns


def n_rows(x: Any) -> int:
    """Count the rows of any supported input."""
    kind = input_kind(x)
    if kind in ("pandas", "polars"):
        return int(x.shape[0])
    if kind == "mapping":
        first = next(iter(x.values()))
        return len(first)
    if kind == "arrow":
        return len(next(iter(arrow_columns(x).values())))
    return int(np.asarray(x).shape[0])


def raw_columns(x: Any) -> list[tuple[str, Any]]:
    """List ``(name, column)`` pairs of the input, in order."""
    kind = input_kind(x)
    if kind == "pandas":
        return [(str(c), x[c]) for c in x.columns]
    if kind == "polars":
        return [(str(c), x.get_column(c)) for c in x.columns]
    if kind == "mapping":
        return [(str(k), v) for k, v in x.items()]
    if kind == "arrow":
        return list(arrow_columns(x).items())
    arr = np.asarray(x)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {arr.shape}")
    return [(f"f{j}", arr[:, j]) for j in range(arr.shape[1])]


def get_column(x: Any, name: str, position: int) -> Any:
    """Column ``name`` of a named input, or column ``position`` of a matrix.

    Names are the ``str`` of the labels, so non-string labels (e.g. the integer
    column labels of a pandas DataFrame built from an array) are matched by text.
    """
    kind = input_kind(x)
    if kind == "polars":
        return x.get_column(name)
    if kind == "arrow":
        return arrow_columns(x)[name]
    if kind in ("pandas", "mapping"):
        keys = x.columns if kind == "pandas" else x.keys()
        if name in keys:
            return x[name]
        for key in keys:
            if str(key) == name:
                return x[key]
        raise KeyError(name)
    return np.asarray(x)[:, position]


def check_input(x: Any) -> None:
    """Reject inputs no estimator accepts, with scikit-learn's error messages."""
    if hasattr(x, "tocsr") or type(x).__module__.startswith("scipy.sparse"):
        raise TypeError(
            "Sparse data was passed, but dense data is required. Use '.toarray()' to "
            "convert to a dense numpy array."
        )
    kind = input_kind(x)
    if kind == "arrow":
        columns = arrow_columns(x)
        if not columns:
            raise ValueError("Found array with 0 feature(s) while a minimum of 1 is required.")
        if len(next(iter(columns.values()))) == 0:
            raise ValueError("Found array with 0 sample(s) while a minimum of 1 is required.")
        return
    if kind == "mapping":
        if not x:
            raise ValueError("Found array with 0 feature(s) while a minimum of 1 is required.")
        return
    if kind in ("pandas", "polars"):
        shape = tuple(x.shape)
    else:
        arr = np.asarray(x)
        if arr.dtype.kind == "c":
            raise ValueError("Complex data not supported")
        if arr.ndim != 2:
            raise ValueError(
                f"Expected 2D array, got {arr.ndim}D array instead. Reshape your data "
                "either using array.reshape(-1, 1) if your data has a single feature or "
                "array.reshape(1, -1) if it contains a single sample."
            )
        shape = arr.shape
    if shape[0] == 0:
        raise ValueError(
            f"Found array with 0 sample(s) (shape={shape}) while a minimum of 1 is required."
        )
    if shape[1] == 0:
        raise ValueError(
            f"Found array with 0 feature(s) (shape={shape}) while a minimum of 1 is required."
        )


def _dtype_name(col: Any) -> str:
    """Normalised dtype name: polars class name, pandas/numpy dtype string."""
    if _module_root(col) == "polars":
        return type(col.dtype).__name__
    return str(getattr(col, "dtype", np.asarray(col).dtype))


def _is_missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or v is getattr(np, "nan", None)


def _to_numpy(col: Any) -> np.ndarray:
    root = _module_root(col)
    if root == "pandas":
        return col.to_numpy()
    if root == "polars":
        return col.to_numpy()
    return np.asarray(col)


def _numpy_dtype(col: Any) -> np.dtype | None:
    """Return the column's numpy dtype, or ``None`` for polars / pandas extension dtypes."""
    if _module_root(col) == "polars":
        return None
    dt = getattr(col, "dtype", None)
    if dt is None:
        return np.asarray(col).dtype
    return dt if isinstance(dt, np.dtype) else None


def _detect_kind(col: Any, categorical: bool | None) -> tuple[Kind | Literal["vector"], str]:
    """Decide the feature kind of a raw column."""
    dt = _dtype_name(col)
    if dt in ("category", "Categorical", "Enum"):
        return "categorical", dt
    if dt in ("Array", "List"):
        return "vector", dt
    arr_dt = _numpy_dtype(col)
    if isinstance(col, np.ndarray) and col.ndim == 2:
        return "vector", dt
    if dt in ("String", "Utf8", "object", "string", "str") or (
        arr_dt is not None and arr_dt.kind in "OUS"
    ):
        if categorical is False:
            raise TypeError("string columns can only be categorical")
        if dt == "object":
            values = _to_numpy(col)
            first = next((v for v in values if not _is_missing(v)), None)
            if isinstance(first, (np.ndarray, list, tuple)):
                return "vector", dt
        return "categorical", dt
    if categorical:
        return "categorical", dt
    return "numerical", dt


def _numerical_array(col: Any) -> np.ndarray:
    """1-D array for a numerical column, zero-copy for supported dtypes."""
    root = _module_root(col)
    if root == "pandas":
        dt = col.dtype
        if isinstance(dt, np.dtype) and dt.kind in "fiub":
            arr = col.to_numpy()
        else:  # nullable extension dtypes
            arr = col.to_numpy(dtype="float64", na_value=np.nan)
    elif root == "polars":
        arr = col.to_numpy()
    else:
        arr = np.asarray(col)
    if arr.ndim != 1:
        raise ValueError(f"expected a 1-D column, got shape {arr.shape}")
    if arr.dtype == np.bool_:
        return arr.view(np.uint8)
    if arr.dtype.type in _ZERO_COPY_DTYPES:
        if any(s < 0 for s in arr.strides):
            return np.ascontiguousarray(arr)
        return arr
    if arr.dtype.kind in "iuf":
        return arr.astype(np.float64)
    try:
        return arr.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"cannot convert column of dtype {arr.dtype} to numbers") from exc


def _vector_matrix(col: Any) -> np.ndarray:
    root = _module_root(col)
    if root == "polars":
        arr = col.to_numpy()
        if arr.dtype == object:
            arr = np.stack([np.asarray(v, dtype=np.float64) for v in arr])
    elif isinstance(col, np.ndarray) and col.ndim == 2:
        arr = col
    else:
        arr = np.stack([np.asarray(v, dtype=np.float64) for v in _to_numpy(col)])
    if arr.ndim != 2:
        raise ValueError("vector columns must be 2-D")
    if arr.dtype.type not in _ZERO_COPY_DTYPES:
        arr = arr.astype(np.float64)
    return arr


_VOCAB_DTYPES = ("category", "Categorical", "Enum", "String", "Utf8", "object", "string", "str")


def _uses_vocabulary(col: Any, dt: str) -> bool:
    """Tell whether categories are labels (strings, categorical dtypes), not integer codes."""
    if dt in _VOCAB_DTYPES:
        return True
    if _module_root(col) == "polars":
        return False
    arr_dt = _numpy_dtype(col)
    return arr_dt is not None and arr_dt.kind in "OUS"


#: Largest integer code accepted as a category id (larger codes are labels).
_MAX_CODE = 2**24


def _valid_codes(col: Any) -> bool:
    """Tell whether numeric categories can be used as codes directly.

    Codes must be integral and below :data:`_MAX_CODE` (negative / NaN = missing).
    Other values (fractions, infinities, huge ids) are treated as labels.
    """
    codes = _numerical_array(col)
    if codes.dtype.kind == "f":
        codes = codes[~np.isnan(codes)]
        if not (np.isfinite(codes).all() and (codes == np.floor(codes)).all()):
            return False
    return not codes.size or bool(codes.max() < _MAX_CODE)


def _vocabulary(col: Any, dt: str) -> list[Any]:
    """Category vocabulary of a column (declared categories, else sorted uniques)."""
    root = _module_root(col)
    if root == "pandas" and dt == "category":
        return list(col.cat.categories)
    if root == "polars" and dt == "Enum":
        return list(col.dtype.categories.to_list())
    if root == "polars" and dt == "Categorical":
        col = col.cast(str)
    values = _to_numpy(col)
    uniques = {v for v in values.tolist() if not _is_missing(v)}
    return sorted(uniques, key=lambda v: (str(type(v)), v))


def _encode(col: Any, info: FeatureInfo) -> np.ndarray:
    """Integer codes (-1 = missing/unknown) for a categorical column."""
    cats = info.categories
    root = _module_root(col)
    if cats is None:
        # Integer (or float with NaN) codes given directly.
        arr = _numerical_array(col)
        if arr.dtype.kind == "f" or arr.dtype.type in (np.int32, np.int64, np.uint8):
            return arr
        return arr.astype(np.int64)
    if root == "pandas" and str(col.dtype) == "category":
        if list(col.cat.categories) == cats:
            return col.cat.codes.to_numpy().astype(np.int32, copy=False)
        import pandas as pd  # only reached when pandas data is given

        return pd.Categorical(col, categories=cats).codes.astype(np.int32, copy=False)
    if root == "polars" and _dtype_name(col) in ("Categorical", "Enum"):
        col = col.cast(str)
    mapping = {c: i for i, c in enumerate(cats)}
    values = _to_numpy(col)
    return np.fromiter(
        (mapping.get(v, -1) for v in values.tolist()), dtype=np.int32, count=len(values)
    )


# Tokenisation of models saved before text moved into the core pipeline.
_TOKEN = re.compile(r"\w+")


def tokenize(text: Any) -> set[str]:
    """Distinct lower-case word tokens of a text (missing values have none)."""
    if _is_missing(text):
        return set()
    return set(_TOKEN.findall(str(text).lower()))


def _token_matrix(col: Any, vocabulary: list[str]) -> np.ndarray:
    """Fortran-ordered ``uint8`` matrix: entry (i, j) = text i contains token j."""
    index = {t: j for j, t in enumerate(vocabulary)}
    texts = _to_numpy(col).tolist()
    out = np.zeros((len(texts), len(vocabulary)), dtype=np.uint8, order="F")
    for i, text in enumerate(texts):
        for tok in tokenize(text):
            j = index.get(tok)
            if j is not None:
                out[i, j] = 1
    return out


def _resolve_columns(spec: Sequence[Any], raw: list[tuple[str, Any]], what: str) -> set[str]:
    """Column names designated by names, indices or a boolean mask."""
    items = list(spec)
    if items and all(isinstance(v, (bool, np.bool_)) for v in items):
        if len(items) != len(raw):
            raise ValueError(f"{what} mask length must equal the number of columns")
        return {raw[i][0] for i, flag in enumerate(items) if flag}
    out = {raw[int(v)][0] if isinstance(v, (int, np.integer)) else str(v) for v in items}
    unknown = out - {n for n, _ in raw}
    if unknown:
        raise ValueError(f"unknown {what}: {sorted(unknown)}")
    return out


def infer_schema(
    x: Any,
    *,
    categorical_features: str | Sequence[Any] | None = "auto",
    text_features: Sequence[Any] | None = None,
    geo_columns: Sequence[str] = (),
    exclude: Sequence[str] = (),
) -> Schema:
    """Learn the feature layout of ``x``.

    ``categorical_features``: ``"auto"`` (strings / categorical dtypes), ``None``
    (same as "auto"), ``"all"``, or a list of column names, indices, or a boolean
    mask that forces columns to be categorical. ``text_features``: columns to
    tokenise. ``geo_columns``: point-geometry columns.
    """
    kind = input_kind(x)
    raw = [(n, c) for n, c in raw_columns(x) if n not in exclude]
    text = _resolve_columns(text_features, raw, "text_features") if text_features else set()
    forced: set[str] = set()
    if categorical_features == "all":
        forced = {n for n, _ in raw} - text
    elif categorical_features not in (None, "auto"):
        assert not isinstance(categorical_features, str)
        forced = _resolve_columns(categorical_features, raw, "categorical_features")
    if forced & text:
        raise ValueError(f"columns both categorical and text: {sorted(forced & text)}")
    geo = set(geo_columns)
    if geo & (forced | text):
        raise ValueError(
            f"point columns cannot be categorical or text: {sorted(geo & (forced | text))}"
        )
    schema = Schema(kind)
    for name, col in raw:
        if name in geo:
            schema.features.append(FeatureInfo(f"{name}:lat", "numerical", name, coord="y"))
            schema.features.append(FeatureInfo(f"{name}:lng", "numerical", name, coord="x"))
            continue
        if name in text:
            schema.texts.append(name)
            continue
        fkind, dt = _detect_kind(col, True if name in forced else None)
        if fkind == "vector":
            dim = _vector_matrix(col).shape[1]
            for i in range(dim):
                schema.features.append(FeatureInfo(f"{name}[{i}]", "numerical", name, i))
        elif fkind == "categorical":
            if _uses_vocabulary(col, dt) or not _valid_codes(col):
                cats = _vocabulary(col, dt)
                schema.features.append(
                    FeatureInfo(name, "categorical", name, None, cats, len(cats))
                )
            else:
                # Integer codes given directly; negative / NaN codes are missing.
                codes = _numerical_array(col)
                valid = codes[~np.isnan(codes)] if codes.dtype.kind == "f" else codes
                card = int(valid.max()) + 1 if valid.size else 0
                schema.features.append(
                    FeatureInfo(name, "categorical", name, None, None, max(card, 0))
                )
        else:
            schema.features.append(FeatureInfo(name, "numerical", name))
    if not schema.features and not schema.texts:
        raise ValueError("no features to train on")
    schema.inputs = [n for n, _ in raw]
    return schema


def to_core_columns(x: Any, schema: Schema, owner: str = "the model") -> list[CoreColumn]:
    """Convert ``x`` into the core column list described by ``schema``."""
    kind = input_kind(x)
    names = [n for n, _ in raw_columns(x)] if kind != "numpy" else None
    if kind == "numpy":
        arr = np.asarray(x)
        if arr.ndim != 2:
            raise ValueError(f"expected a 2-D array, got shape {arr.shape}")
        n_sources = len(schema.sources)
        if arr.shape[1] != n_sources:
            raise ValueError(
                f"X has {arr.shape[1]} features, but {owner} is expecting {n_sources} "
                "features as input."
            )
    elif names is not None:
        missing = set(schema.sources) - set(names)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
    out: list[CoreColumn] = []
    vector_cache: dict[str, np.ndarray] = {}
    token_cache: dict[str, np.ndarray] = {}
    token_pos: dict[str, int] = {}
    point_cache: dict[str, np.ndarray] = {}
    positions = {s: i for i, s in enumerate(schema.sources)}
    for f in schema.features:
        if f.derived:
            continue
        col = get_column(x, f.source, positions[f.source])
        if f.coord is not None:
            if f.source not in point_cache:
                from bamboo_forest._geo import point_matrix

                point_cache[f.source] = point_matrix(_to_numpy(col).tolist())
            j = 0 if f.coord == "x" else 1
            out.append((f.name, "numerical", point_cache[f.source][:, j], 0))
        elif f.token is not None:
            if f.source not in token_cache:
                vocab = [g.token for g in schema.features if g.source == f.source]
                token_cache[f.source] = _token_matrix(col, [t for t in vocab if t is not None])
                token_pos[f.source] = 0
            j = token_pos[f.source]
            token_pos[f.source] = j + 1
            out.append((f.name, "numerical", token_cache[f.source][:, j], 0))
        elif f.vector_index is not None:
            if f.source not in vector_cache:
                vector_cache[f.source] = _vector_matrix(col)
            out.append((f.name, "numerical", vector_cache[f.source][:, f.vector_index], 0))
        elif f.kind == "categorical":
            out.append((f.name, "categorical", _encode(col, f), f.cardinality))
        else:
            out.append((f.name, "numerical", _numerical_array(col), 0))
    for name in schema.texts:
        values = _to_numpy(get_column(x, name, positions[name])).tolist()
        texts = [None if _is_missing(v) else v if isinstance(v, str) else str(v) for v in values]
        out.append((name, "text", texts, 0))
    return out


def take_rows(x: Any, idx: np.ndarray) -> Any:
    """Rows ``idx`` of any supported input (copies)."""
    kind = input_kind(x)
    if kind == "pandas":
        return x.iloc[idx]
    if kind == "polars":
        return x[idx]
    if kind == "mapping":
        return {k: np.asarray(v)[idx] for k, v in x.items()}
    if kind == "arrow":
        return {k: v[idx] for k, v in arrow_columns(x).items()}
    return np.asarray(x)[idx]


def column_as_array(x: Any, name: str) -> np.ndarray:
    """Return a named column of a DataFrame / mapping as a numpy array."""
    if input_kind(x) == "numpy":
        raise TypeError("a label column name requires a DataFrame or a mapping input")
    return np.asarray(_to_numpy(get_column(x, name, -1)))
