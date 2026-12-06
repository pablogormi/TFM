"""Máscaras de perturbación y referencias (*baselines*), independientes del modelo.

Generamos las máscaras de RISE (rejilla clásica de Petsiuk et al. y versión alineada con las variables),
las máscaras de oclusión por variable y las imágenes de referencia para IG, RISE y oclusión.
Una máscara vale 1 donde conservamos la imagen y 0 donde ponemos la referencia.
"""

from __future__ import annotations

import numpy as np

from .mapping import FeatureMapping


def apply_masks(x, masks, baseline) -> np.ndarray:
    """Mezclamos imagen y referencia: `x * m + baseline * (1 - m)` para cada máscara.

    Parameters
    ----------
    x : numpy.ndarray
        Imagen `(canales, alto, ancho)` o `(1, canales, alto, ancho)`.
    masks : numpy.ndarray
        `(n, alto, ancho)` en `[0, 1]`; se aplican igual a todos los canales.
    baseline : numpy.ndarray
        Misma forma que `x` (o difundible a ella).

    Returns
    -------
    numpy.ndarray
        `(n, canales, alto, ancho)`, `float32`.

    Raises
    ------
    ValueError
        Si las formas no encajan.
    """
    x = np.asarray(x, dtype=np.float32)
    x = x[0] if x.ndim == 4 else x
    b = np.asarray(baseline, dtype=np.float32)
    b = np.broadcast_to(b[0] if b.ndim == 4 else b, x.shape)
    m = np.asarray(masks, dtype=np.float32)
    if m.ndim != 3 or m.shape[1:] != x.shape[1:]:
        raise ValueError(f"masks debe tener forma (n, {x.shape[1]}, {x.shape[2]})")
    m = m[:, None]
    return (x[None] * m + b[None] * (1.0 - m)).astype(np.float32)


def rise_grid_masks(n_masks: int, image_shape, grid_size: int = 8, p_keep: float = 0.5, rng=None) -> np.ndarray:
    """Generamos las máscaras suaves de RISE (Petsiuk et al., 2018).

    Muestreamos una rejilla binaria `grid_size x grid_size`, la ampliamos con interpolación bilineal a
    `(grid_size + 1) * celda` y recortamos con un desplazamiento aleatorio, como el método original.
    A diferencia de Joel (bloques del tamaño del parche del ViT, sin desplazamiento), esta versión no
    depende de la arquitectura.

    Parameters
    ----------
    n_masks : int
    image_shape : tuple of int
        `(alto, ancho)`.
    grid_size : int, default 8
    p_keep : float, default 0.5
        Probabilidad de conservar cada celda.
    rng : numpy.random.Generator or int, optional

    Returns
    -------
    numpy.ndarray
        `(n_masks, alto, ancho)`, `float32` en `[0, 1]`.

    Raises
    ------
    ValueError
        Si `p_keep` no está en `(0, 1]` o `grid_size < 1`.
    """
    from skimage.transform import resize

    if not 0 < p_keep <= 1:
        raise ValueError("p_keep debe estar en (0, 1]")
    if grid_size < 1:
        raise ValueError("grid_size debe ser >= 1")
    rng = np.random.default_rng(rng)
    h, w = image_shape
    cell_h, cell_w = int(np.ceil(h / grid_size)), int(np.ceil(w / grid_size))
    up_h, up_w = (grid_size + 1) * cell_h, (grid_size + 1) * cell_w
    grids = (rng.random((n_masks, grid_size, grid_size)) < p_keep).astype(float)
    masks = np.empty((n_masks, h, w), dtype=np.float32)
    for i in range(n_masks):
        up = resize(grids[i], (up_h, up_w), order=1, mode="reflect", anti_aliasing=False)
        dy, dx = rng.integers(0, cell_h), rng.integers(0, cell_w)
        masks[i] = up[dy:dy + h, dx:dx + w]
    return masks


def rise_feature_masks(n_masks: int, mapping: FeatureMapping, p_keep: float = 0.5, unit: str = "core",
                       rng=None) -> tuple:
    """Generamos máscaras de RISE alineadas con las variables: cada grupo de celda se conserva o no entero.

    Los píxeles que no pertenecen a ninguna variable se conservan siempre, así no influyen en la
    puntuación. Las variables que comparten celda forman un grupo y se muestrean juntas.

    Parameters
    ----------
    n_masks : int
    mapping : FeatureMapping
    p_keep : float, default 0.5
    unit : {"core", "footprint"}, default "core"
        Con `footprint` cada píxel del *blur* de TINTO va a la variable de mayor peso.
    rng : numpy.random.Generator or int, optional

    Returns
    -------
    masks : numpy.ndarray
        `(n_masks, alto, ancho)`, `float32` binaria.
    keep : numpy.ndarray
        `(n_masks, n_grupos)` `bool`, qué grupos se conservan en cada máscara.
    groups : list of list of str
        Variables de cada grupo (ver `FeatureMapping.label_map`).

    Raises
    ------
    ValueError
        Si `p_keep` no está en `(0, 1]`.
    """
    if not 0 < p_keep <= 1:
        raise ValueError("p_keep debe estar en (0, 1]")
    rng = np.random.default_rng(rng)
    labels, groups = mapping.label_map(unit)
    keep = rng.random((n_masks, len(groups))) < p_keep
    keep_ext = np.concatenate([keep, np.ones((n_masks, 1), dtype=bool)], axis=1)
    # El índice -1 cae en la última columna, la del fondo, que siempre se conserva.
    masks = keep_ext[:, labels].astype(np.float32)
    return masks, keep, groups


def feature_occlusion_masks(mapping: FeatureMapping, unit: str = "core") -> np.ndarray:
    """Construimos una máscara por variable que oculta sus píxeles (0) y conserva el resto (1).

    Parameters
    ----------
    mapping : FeatureMapping
    unit : {"core", "footprint"}, default "core"
        `footprint` oculta todo el *blur* de TINTO, que puede incluir píxeles de variables vecinas.

    Returns
    -------
    numpy.ndarray
        `(n_features, alto, ancho)`, `float32`.
    """
    return (mapping.unit_weights(unit) <= 0).astype(np.float32)


def mean_baseline(train_images) -> np.ndarray:
    """Calculamos la imagen media de TRAIN, la referencia de IG que usó Joel.

    Parameters
    ----------
    train_images : numpy.ndarray
        `(n, canales, alto, ancho)` solo de la partición de entrenamiento.

    Returns
    -------
    numpy.ndarray
        `(1, canales, alto, ancho)`, `float32`.
    """
    return np.asarray(train_images, dtype=np.float32).mean(axis=0, keepdims=True)


def constant_baseline(like, value: float = 0.0) -> np.ndarray:
    """Creamos una referencia constante con la forma de `like`.

    Parameters
    ----------
    like : numpy.ndarray
        `(canales, alto, ancho)` o `(1, canales, alto, ancho)`.
    value : float, default 0.0

    Returns
    -------
    numpy.ndarray
        `(1, canales, alto, ancho)`, `float32`.
    """
    like = np.asarray(like)
    shape = like.shape if like.ndim == 4 else (1,) + like.shape
    return np.full((1,) + tuple(shape[1:]), value, dtype=np.float32)


def tabular_mean_baseline(renderer, X_train) -> np.ndarray:
    """Generamos la imagen de la fila media de TRAIN con el renderizador de TINTOlib.

    A diferencia de la imagen media, es una imagen que TINTOlib podría producir (respeta la
    normalización por imagen del PNG y el reparto del *blur*).

    Parameters
    ----------
    renderer : ImageRenderer
    X_train : pandas.DataFrame
        Filas de TRAIN sin el objetivo.

    Returns
    -------
    numpy.ndarray
        `(1, canales, alto, ancho)`, `float32`.

    Raises
    ------
    ValueError
        Si el renderizador es IGTD sin `igtd_value_range` (una sola fila cambiaría la normalización).
    """
    import pandas as pd

    if renderer.mapping.method == "igtd" and renderer.igtd_value_range is None:
        raise ValueError("Con IGTD fijamos igtd_value_range en el renderizador (p. ej. (0, 1))")
    mean_row = pd.DataFrame([X_train[renderer.mapping.features].mean()])
    return renderer.render(mean_row)
