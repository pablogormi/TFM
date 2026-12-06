"""Permutation importance sobre las columnas tabulares ORIGINALES, pasando por TINTOlib.

Permutamos una columna (o un grupo de columnas one-hot) en la tabla, rehacemos las imágenes con el
renderizador y medimos cuánto empeora la métrica del modelo. Es una importancia global, en el
lenguaje de la tabla y comparable entre TINTO, REFINED e IGTD; no depende de a qué píxeles vaya
cada variable, así que separa también las variables que TINTO coloca en la misma celda.

Seguimos el algoritmo de `sklearn.inspection.permutation_importance` (Breiman, 2001), pero con
grupos de columnas y con la tabla → imagen dentro de la función de puntuación.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

METRICS = ("accuracy", "neg_log_loss", "neg_rmse", "neg_mae")


def _log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def score_outputs(outputs, y, task: str, metric: str, output_kind: str = "logits") -> float:
    """Calculamos una métrica donde más alto es mejor a partir de las salidas del modelo.

    Parameters
    ----------
    outputs : numpy.ndarray
        `(n, n_salidas)`.
    y : array-like
        Etiquetas (clasificación) o valores reales (regresión).
    task : {"binary", "multiclass", "regression"}
    metric : {"accuracy", "neg_log_loss", "neg_rmse", "neg_mae"}
    output_kind : {"logits", "probabilities"}, default "logits"

    Returns
    -------
    float

    Raises
    ------
    ValueError
        Si la métrica no encaja con la tarea.
    """
    out = np.asarray(outputs, dtype=float)
    out = out[:, None] if out.ndim == 1 else out
    y = np.asarray(y)
    if metric not in METRICS:
        raise ValueError(f"metric debe ser uno de {METRICS}")
    if task == "regression":
        if metric not in ("neg_rmse", "neg_mae"):
            raise ValueError("En regresión usamos neg_rmse o neg_mae")
        err = out[:, 0] - y.astype(float)
        return float(-np.sqrt(np.mean(err**2))) if metric == "neg_rmse" else float(-np.mean(np.abs(err)))
    if metric in ("neg_rmse", "neg_mae"):
        raise ValueError("En clasificación usamos accuracy o neg_log_loss")
    if out.shape[1] == 1:
        # Binaria con una salida: pasamos a dos columnas para tratarla como multiclase.
        if output_kind == "logits":
            out = np.concatenate([np.zeros_like(out), out], axis=1)
        else:
            p = np.clip(out, 1e-12, 1 - 1e-12)
            out = np.log(np.concatenate([1 - p, p], axis=1))
    elif output_kind == "probabilities":
        out = np.log(np.clip(out, 1e-12, None))
    labels = y.astype(int)
    if metric == "accuracy":
        return float(np.mean(out.argmax(axis=1) == labels))
    return float(np.mean(_log_softmax(out)[np.arange(len(labels)), labels]))


def make_image_score_fn(renderer, adapter, task: str, metric: str, output_kind: str = "logits") -> Callable:
    """Componemos tabla → imagen (TINTOlib) → modelo → métrica en una función `score(X, y)`.

    Parameters
    ----------
    renderer : ImageRenderer
        Renderizador ajustado en TRAIN.
    adapter : object
        Cualquier objeto con `predict`.
    task, metric, output_kind : str
        Ver `score_outputs`.

    Returns
    -------
    callable
        `score(X: DataFrame, y) -> float`.
    """
    def score(X, y):
        return score_outputs(adapter.predict(renderer.render(X)), y, task, metric, output_kind)

    return score


def one_hot_groups(columns, original_columns) -> dict:
    """Agrupamos las columnas one-hot `variable_nivel` bajo su variable original.

    Parameters
    ----------
    columns : sequence of str
        Columnas que recibe TINTOlib.
    original_columns : sequence of str
        Variables antes del one-hot.

    Returns
    -------
    dict
        `{variable: [columnas]}`, incluidas las variables sin one-hot (una sola columna).

    Raises
    ------
    ValueError
        Si alguna columna no se puede asignar o queda en dos variables.

    Examples
    --------
    >>> one_hot_groups(["age", "occ_1", "occ_2"], ["age", "occ"])
    {'age': ['age'], 'occ': ['occ_1', 'occ_2']}
    """
    groups = {o: [] for o in original_columns}
    for col in columns:
        owners = [o for o in original_columns if col == o or col.startswith(f"{o}_")]
        if len(owners) != 1:
            # Si hay prefijos anidados (a y a_b), nos quedamos con el más largo.
            owners = sorted(owners, key=len)[-1:] if owners else []
        if not owners:
            raise ValueError(f"La columna {col!r} no pertenece a ninguna variable original")
        groups[owners[0]].append(col)
    return {k: v for k, v in groups.items() if v}


def permutation_importance(score_fn: Callable, X: pd.DataFrame, y, groups: dict | None = None,
                           n_repeats: int = 5, rng=None) -> pd.DataFrame:
    """Calculamos permutation importance por variable (o grupo de columnas).

    Para cada grupo y repetición permutamos las filas de sus columnas a la vez (conservando la
    relación entre los niveles one-hot) y medimos `score(X) - score(X permutada)`.

    Parameters
    ----------
    score_fn : callable
        `score(X, y) -> float`, más alto es mejor (por ejemplo `make_image_score_fn`).
    X : pandas.DataFrame
        Filas tabulares originales (TRAIN o validación, nunca TEST durante el desarrollo).
    y : array-like
    groups : dict, optional
        `{nombre: [columnas]}`; por defecto cada columna es su propio grupo.
    n_repeats : int, default 5
    rng : numpy.random.Generator or int, optional

    Returns
    -------
    pandas.DataFrame
        Indexado por grupo, con `importance_mean`, `importance_std` y una columna por repetición;
        `df.attrs["baseline_score"]` guarda la puntuación sin permutar. Ordenado de mayor a menor.

    Raises
    ------
    ValueError
        Si algún grupo menciona columnas que no están en `X`.
    """
    rng = np.random.default_rng(rng)
    X = X.reset_index(drop=True)
    groups = groups or {c: [c] for c in X.columns}
    missing = sorted({c for cols in groups.values() for c in cols} - set(X.columns))
    if missing:
        raise ValueError(f"Columnas de groups que no están en X: {missing}")
    base = float(score_fn(X, y))
    rows = {}
    for name, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            permuted = X.copy()
            perm = rng.permutation(len(X))
            permuted[list(cols)] = X[list(cols)].to_numpy()[perm]
            drops.append(base - float(score_fn(permuted, y)))
        rows[name] = {"importance_mean": float(np.mean(drops)), "importance_std": float(np.std(drops)),
                      **{f"repeat_{r}": d for r, d in enumerate(drops)}}
    df = pd.DataFrame.from_dict(rows, orient="index").sort_values("importance_mean", ascending=False)
    df.attrs["baseline_score"] = base
    return df
