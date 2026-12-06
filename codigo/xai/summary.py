"""Resúmenes globales, normalización y acuerdo entre rankings de importancia."""

from __future__ import annotations

import numpy as np
import pandas as pd

NORMALIZATIONS = ("minmax", "l1", "maxabs", "none")


def normalize_scores(scores, how: str = "maxabs"):
    """Normalizamos un vector o mapa de importancias para poder compararlo.

    Parameters
    ----------
    scores : array-like or pandas.Series
    how : {"minmax", "l1", "maxabs", "none"}, default "maxabs"
        `maxabs` conserva el signo (útil para IG); `minmax` lleva a `[0, 1]` como Joel; `l1` hace que
        la suma de valores absolutos sea 1.

    Returns
    -------
    numpy.ndarray or pandas.Series
        Del mismo tipo que la entrada; un vector constante (o nulo) se devuelve como ceros.

    Raises
    ------
    ValueError
        Si `how` no es válido.
    """
    is_series = isinstance(scores, pd.Series)
    a = scores.to_numpy(dtype=float) if is_series else np.asarray(scores, dtype=float)
    if how == "none":
        out = a.copy()
    elif how == "minmax":
        span = a.max() - a.min()
        out = (a - a.min()) / span if span > 0 else np.zeros_like(a)
    elif how == "l1":
        total = np.abs(a).sum()
        out = a / total if total > 0 else np.zeros_like(a)
    elif how == "maxabs":
        top = np.abs(a).max()
        out = a / top if top > 0 else np.zeros_like(a)
    else:
        raise ValueError(f"how debe ser uno de {NORMALIZATIONS}")
    return pd.Series(out, index=scores.index, name=scores.name) if is_series else out


def summarize_importance(per_sample: pd.DataFrame) -> pd.DataFrame:
    """Resumimos importancias locales (una fila por muestra, una columna por variable).

    Parameters
    ----------
    per_sample : pandas.DataFrame

    Returns
    -------
    pandas.DataFrame
        Por variable: `mean`, `mean_abs`, `std`, `cv` (`std / |mean|`, como Joel pero con valor absoluto)
        y `rank` por `mean_abs`, ordenado de mayor a menor.
    """
    mean = per_sample.mean()
    out = pd.DataFrame({"mean": mean, "mean_abs": per_sample.abs().mean(), "std": per_sample.std(ddof=1)})
    out["cv"] = out["std"] / (out["mean"].abs() + 1e-12)
    out = out.sort_values("mean_abs", ascending=False)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def top_k(scores: pd.Series, k: int, by_abs: bool = True) -> list:
    """Devolvemos las `k` variables más importantes.

    Parameters
    ----------
    scores : pandas.Series
    k : int
    by_abs : bool, default True

    Returns
    -------
    list of str
    """
    key = scores.abs() if by_abs else scores
    return list(key.sort_values(ascending=False).index[:k])


def rank_agreement(a: pd.Series, b: pd.Series, k: int = 5, by_abs: bool = True) -> dict:
    """Medimos el acuerdo entre dos importancias por variable.

    Parameters
    ----------
    a, b : pandas.Series
        Indexadas por variable (se usa la intersección de índices).
    k : int, default 5
    by_abs : bool, default True

    Returns
    -------
    dict
        `spearman` (correlación de rangos), `kendall` y `jaccard_top_k`.
    """
    from scipy.stats import kendalltau, spearmanr

    common = a.index.intersection(b.index)
    x = a[common].abs() if by_abs else a[common]
    y = b[common].abs() if by_abs else b[common]
    ta, tb = set(top_k(x, k, False)), set(top_k(y, k, False))
    return {"spearman": float(spearmanr(x, y).statistic), "kendall": float(kendalltau(x, y).statistic),
            "jaccard_top_k": len(ta & tb) / len(ta | tb) if ta | tb else 1.0}
