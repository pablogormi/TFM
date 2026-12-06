"""Agregación de mapas de atribución por píxel a una importancia por variable tabular.

Todas las funciones reciben mapas NumPy y un `FeatureMapping`; no dependen del modelo ni del framework.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .mapping import FeatureMapping

REDUCTIONS = ("sum", "mean", "center")
CHANNEL_REDUCTIONS = ("sum", "mean", "abs_sum", "max")


def reduce_channels(attribution, how: str = "sum") -> np.ndarray:
    """Reducimos un mapa con canales a un mapa 2D.

    Parameters
    ----------
    attribution : array-like
        `(alto, ancho)` o `(canales, alto, ancho)` (convenio de PyTorch).
    how : {"sum", "mean", "abs_sum", "max"}, default "sum"
        `sum` conserva la completitud de Integrated Gradients; `abs_sum` da la magnitud sin signo.

    Returns
    -------
    numpy.ndarray
        `(alto, ancho)`, `float64`.

    Raises
    ------
    ValueError
        Si la forma o `how` no son válidos.
    """
    a = np.asarray(attribution, dtype=float)
    if a.ndim == 2:
        return a
    if a.ndim != 3:
        raise ValueError("attribution debe tener forma (alto, ancho) o (canales, alto, ancho)")
    if how == "sum":
        return a.sum(axis=0)
    if how == "mean":
        return a.mean(axis=0)
    if how == "abs_sum":
        return np.abs(a).sum(axis=0)
    if how == "max":
        return a.max(axis=0)
    raise ValueError(f"how debe ser uno de {CHANNEL_REDUCTIONS}")


def resize_map(heatmap, shape, mode: str = "nearest") -> np.ndarray:
    """Llevamos un mapa de una capa (Grad-CAM, rejilla RISE) al tamaño de la imagen.

    Parameters
    ----------
    heatmap : array-like
        Mapa 2D.
    shape : tuple of int
        `(alto, ancho)` destino.
    mode : {"nearest", "bilinear"}, default "nearest"
        `nearest` mantiene cada celda como un bloque (adecuado si el tamaño destino es múltiplo);
        `bilinear` interpola como la mayoría de implementaciones de Grad-CAM.

    Returns
    -------
    numpy.ndarray
        Mapa `(alto, ancho)`, `float64`.

    Raises
    ------
    ValueError
        Si `mode` no es válido.
    """
    from skimage.transform import resize

    order = {"nearest": 0, "bilinear": 1}.get(mode)
    if order is None:
        raise ValueError("mode debe ser 'nearest' o 'bilinear'")
    h = np.asarray(heatmap, dtype=float)
    if h.shape == tuple(shape):
        return h.copy()
    return resize(h, shape, order=order, mode="edge", anti_aliasing=False, preserve_range=True)


def aggregate_to_features(attribution, mapping: FeatureMapping, unit: str = "core", reduction: str = "sum",
                          channel_reduction: str = "sum", weights=None) -> pd.Series:
    """Agregamos un mapa por píxel a una puntuación por variable tabular.

    Parameters
    ----------
    attribution : array-like
        `(alto, ancho)` o `(canales, alto, ancho)` con el tamaño de la imagen del mapa.
    mapping : FeatureMapping
    unit : {"core", "footprint"}, default "core"
        Píxeles de cada variable: su bloque central o todo su *blur* de TINTO.
    reduction : {"sum", "mean", "center"}, default "sum"
        - `sum`: suma ponderada con la partición de `mapping.partition(unit)`. Es la adecuada para
          métodos aditivos (IG, Expected Gradients): la suma sobre variables más `unassigned_mass`
          es la suma del mapa.
        - `mean`: media ponderada sobre la huella de la variable, adecuada para mapas no aditivos
          (Grad-CAM, RISE).
        - `center`: valor medio del bloque central, el criterio de `map_heatmap_to_features` de Joel.
    channel_reduction : str, default "sum"
        Ver `reduce_channels`.
    weights : numpy.ndarray, optional
        Partición propia `(n_features, alto, ancho)`, por ejemplo `mapping.responsibility(x)` para usar el
        reparto exacto de TINTO de esa muestra. Sustituye a `unit` en `sum` y `mean`.

    Returns
    -------
    pandas.Series
        Indexada por el nombre de la variable.

    Raises
    ------
    ValueError
        Si el tamaño del mapa no coincide con la imagen o `reduction` no es válido.

    Examples
    --------
    >>> m = FeatureMapping(["a", "b"], [0, 0], [0, 1], (1, 2), zoom=2)
    >>> aggregate_to_features(np.array([[1., 1., 0., 2.], [1., 1., 0., 2.]]), m).tolist()
    [4.0, 4.0]
    """
    a = reduce_channels(attribution, channel_reduction)
    if a.shape != mapping.image_shape:
        raise ValueError(f"El mapa mide {a.shape} y la imagen del mapa {mapping.image_shape}; usamos resize_map")
    if reduction == "center":
        values = [float(a[mapping.core_slice(f)].mean()) for f in mapping.features]
        return pd.Series(values, index=mapping.features, dtype=float)
    if reduction not in REDUCTIONS:
        raise ValueError(f"reduction debe ser uno de {REDUCTIONS}")
    if weights is None:
        w = mapping.partition(unit) if reduction == "sum" else mapping.unit_weights(unit)
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != (mapping.n_features,) + mapping.image_shape:
            raise ValueError("weights debe tener forma (n_features, alto, ancho)")
    totals = np.tensordot(w, a, axes=([1, 2], [0, 1]))
    if reduction == "mean":
        mass = w.reshape(mapping.n_features, -1).sum(axis=1)
        totals = np.divide(totals, mass, out=np.zeros_like(totals), where=mass > 0)
    return pd.Series(totals, index=mapping.features, dtype=float)


def unassigned_mass(attribution, mapping: FeatureMapping, unit: str = "core", channel_reduction: str = "sum") -> float:
    """Sumamos la atribución de los píxeles que no pertenecen a ninguna variable.

    En IGTD con celdas vacías o fuera de los *blur* de TINTO, esta masa no llega a ninguna variable;
    conviene informarla para ver si el modelo usa el fondo.

    Parameters
    ----------
    attribution : array-like
    mapping : FeatureMapping
    unit : {"core", "footprint"}, default "core"
    channel_reduction : str, default "sum"

    Returns
    -------
    float
    """
    a = reduce_channels(attribution, channel_reduction)
    covered = mapping.unit_weights(unit).sum(axis=0) > 0
    return float(a[~covered].sum())


def group_scores(scores: pd.Series, groups: dict) -> pd.Series:
    """Sumamos puntuaciones de columnas derivadas (one-hot) en su variable original.

    Parameters
    ----------
    scores : pandas.Series
        Puntuación por columna.
    groups : dict
        `{variable_original: [columnas]}`; las columnas que no aparecen se dejan tal cual.

    Returns
    -------
    pandas.Series

    Examples
    --------
    >>> group_scores(pd.Series({"a_1": 1.0, "a_2": 2.0, "b": 3.0}), {"a": ["a_1", "a_2"]}).to_dict()
    {'a': 3.0, 'b': 3.0}
    """
    out = {}
    used = set()
    for name, cols in groups.items():
        out[name] = float(scores[list(cols)].sum())
        used.update(cols)
    for col, value in scores.items():
        if col not in used:
            out[col] = float(value)
    return pd.Series(out, dtype=float)


def map_heatmap_to_features_joel(mapping_df: pd.DataFrame, heatmap) -> dict:
    """Reproducimos `map_heatmap_to_features` de Joel (`xai/HeatMap.py`) para comparar resultados.

    Indexa el mapa por parches con la celda de la rejilla base y recorta al último parche. Solo es
    correcto cuando cada parche coincide con una celda (IGTD con parche 1, REFINED o TINTO con
    `zoom` igual al tamaño de parche); en otro caso varias celdas caen en el último parche.

    Parameters
    ----------
    mapping_df : pandas.DataFrame
        Columnas `feature,row,column`.
    heatmap : array-like
        Mapa 2D por parches.

    Returns
    -------
    dict
        `{variable: valor}`.
    """
    h = np.asarray(heatmap)
    out = {}
    for _, row in mapping_df.iterrows():
        pr = min(int(row["row"]), h.shape[0] - 1)
        pc = min(int(row["column"]), h.shape[1] - 1)
        out[row["feature"]] = float(h[pr, pc])
    return out
