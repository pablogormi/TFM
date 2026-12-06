"""Figuras de apoyo: mapa de variables, superposición de atribuciones e importancia por variable."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .mapping import FeatureMapping


def _image_2d(image):
    img = np.asarray(image, dtype=float)
    if img.ndim == 4:
        img = img[0]
    if img.ndim == 3:
        img = img[0] if img.shape[0] == 1 else np.moveaxis(img[:3], 0, -1)
    return img


def plot_feature_layout(mapping: FeatureMapping, ax=None, unit: str = "core", fontsize: int = 7):
    """Dibujamos qué variable ocupa cada celda (y su huella de *blur* si `unit="footprint"`).

    Parameters
    ----------
    mapping : FeatureMapping
    ax : matplotlib.axes.Axes, optional
    unit : {"core", "footprint"}, default "core"
    fontsize : int, default 7

    Returns
    -------
    matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt

    ax = ax or plt.subplots(figsize=(5, 5))[1]
    coverage = mapping.unit_weights(unit).sum(axis=0)
    ax.imshow(coverage, cmap="Greys", interpolation="nearest")
    z = mapping.zoom
    for cell, names in mapping.to_frame().groupby(["row", "column"])["feature"]:
        label = "\n".join(names) if len(names) <= 3 else f"{names.iloc[0]}\n+{len(names) - 1}"
        ax.text(cell[1] * z + (z - 1) / 2, cell[0] * z + (z - 1) / 2, label, ha="center", va="center",
                fontsize=fontsize, color="tab:red")
    ax.set_title(f"{mapping.method.upper()}: {mapping.n_features} variables, rejilla {mapping.grid_shape}, zoom {z}")
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def plot_attribution_overlay(image, attribution, mapping: FeatureMapping | None = None, ax=None,
                             alpha: float = 0.5, title: str = "", symmetric: bool = True):
    """Superponemos un mapa de atribución a la imagen y marcamos las celdas de las variables.

    Parameters
    ----------
    image : numpy.ndarray
        `(canales, alto, ancho)` o `(alto, ancho)`.
    attribution : numpy.ndarray
        `(alto, ancho)`.
    mapping : FeatureMapping, optional
        Si se da, rotulamos cada celda con su variable.
    ax : matplotlib.axes.Axes, optional
    alpha : float, default 0.5
    title : str, default ""
    symmetric : bool, default True
        Escala de color simétrica en torno a 0 (atribuciones con signo).

    Returns
    -------
    matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt

    ax = ax or plt.subplots(figsize=(5, 5))[1]
    ax.imshow(_image_2d(image), cmap="gray", interpolation="nearest")
    a = np.asarray(attribution, dtype=float)
    lim = np.abs(a).max() or 1.0
    kwargs = {"vmin": -lim, "vmax": lim, "cmap": "RdBu_r"} if symmetric else {"cmap": "viridis"}
    im = ax.imshow(a, alpha=alpha, interpolation="nearest", **kwargs)
    plt.colorbar(im, ax=ax, fraction=0.046)
    if mapping is not None:
        z = mapping.zoom
        for f, r, c in zip(mapping.features, mapping.rows, mapping.cols):
            ax.add_patch(plt.Rectangle((c * z - 0.5, r * z - 0.5), z, z, fill=False, lw=0.6, ec="black"))
        for cell, names in mapping.to_frame().groupby(["row", "column"])["feature"]:
            ax.text(cell[1] * z + (z - 1) / 2, cell[0] * z + (z - 1) / 2, names.iloc[0][:10]
                    + ("+" if len(names) > 1 else ""), ha="center", va="center", fontsize=6)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def plot_feature_importance(scores: pd.Series, ax=None, title: str = "", top: int | None = None,
                            errors: pd.Series | None = None):
    """Dibujamos un diagrama de barras horizontal de importancia por variable.

    Parameters
    ----------
    scores : pandas.Series
    ax : matplotlib.axes.Axes, optional
    title : str, default ""
    top : int, optional
        Solo las `top` variables de mayor valor absoluto.
    errors : pandas.Series, optional
        Barras de error (por ejemplo `importance_std`).

    Returns
    -------
    matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt

    order = scores.abs().sort_values(ascending=True).index
    if top is not None:
        order = order[-top:]
    ax = ax or plt.subplots(figsize=(5, 0.3 * len(order) + 1))[1]
    s = scores[order]
    ax.barh(range(len(s)), s.to_numpy(), xerr=None if errors is None else errors[order].to_numpy(),
            color=np.where(s.to_numpy() >= 0, "tab:blue", "tab:orange"))
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels(list(order), fontsize=8)
    ax.axvline(0, color="black", lw=0.5)
    ax.set_title(title)
    return ax
