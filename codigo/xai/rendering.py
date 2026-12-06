"""Generación de imágenes en memoria a partir de filas tabulares, igual que TINTOlib.

La API pública de TINTOlib (`transform(data, folder)`) solo escribe ficheros en disco. Para perturbar
variables (permutation importance, oclusión tabular) necesitamos convertir muchas filas modificadas en
imágenes sin pasar por disco. `ImageRenderer` replica las matrices que construye TINTOlib 1.4.0 y la
codificación PNG de `plt.imsave`; `TintolibDiskRenderer` llama a TINTOlib de verdad sobre una carpeta
temporal y sirve de referencia exacta (más lenta) para comprobar el primero.

Las imágenes se devuelven siempre con forma `(n, canales, alto, ancho)` y `float32`, el convenio de PyTorch.
"""

from __future__ import annotations

import io
import os
import tempfile

import numpy as np
import pandas as pd

from .mapping import FeatureMapping, _repeat_zoom

OUTPUTS = ("matrix", "png")
CHANNELS = ("gray", "rgb", "rgba")


def is_gray_cmap(cmap) -> bool:
    """Comprobamos si un `cmap` de matplotlib da R = G = B en todos sus colores.

    Parameters
    ----------
    cmap : str, matplotlib.colors.Colormap or None
        `None` es el `cmap` por defecto de matplotlib (viridis, que no es gris).

    Returns
    -------
    bool
    """
    import matplotlib
    from matplotlib.colors import Colormap

    if not isinstance(cmap, Colormap):
        cmap = matplotlib.colormaps[cmap or matplotlib.rcParams["image.cmap"]]
    colors = cmap(np.linspace(0, 1, 256))
    return bool(np.allclose(colors[:, 0], colors[:, 1]) and np.allclose(colors[:, 1], colors[:, 2]))


def encode_png_like_tintolib(matrix: np.ndarray, cmap=None) -> np.ndarray:
    """Codificamos una matriz como lo hace `MappingMethod._img_to_file` con formato PNG.

    `plt.imsave` sin `vmin`/`vmax` normaliza cada imagen con su propio mínimo y máximo antes de aplicar
    el `cmap` (`matplotlib/image.py`, `Colorizer.set_clim(None, None)`). Pasamos por un PNG en memoria
    para obtener exactamente los mismos bytes que el fichero de TINTOlib.

    Parameters
    ----------
    matrix : numpy.ndarray
        Matriz 2D ya ampliada con el `zoom`.
    cmap : str or None
        Mapa de color de TINTOlib (`image_model.cmap`); `None` usa el de matplotlib por defecto.

    Returns
    -------
    numpy.ndarray
        Forma `(alto, ancho, 4)`, `uint8`, RGBA como el PNG guardado.
    """
    import matplotlib.pyplot as plt
    from PIL import Image

    buffer = io.BytesIO()
    plt.imsave(buffer, matrix, cmap=cmap, format="png")
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("RGBA"))


def rgba_to_channels(rgba_uint8: np.ndarray, channels: str = "gray") -> np.ndarray:
    """Pasamos un PNG RGBA `uint8` al tensor `(canales, alto, ancho)` en `[0, 1]` que verá la CNN.

    Parameters
    ----------
    rgba_uint8 : numpy.ndarray
        Forma `(alto, ancho, 4)`.
    channels : {"gray", "rgb", "rgba"}, default "gray"
        `gray` toma el canal R y solo es válido si R = G = B (los `cmap` grises de TINTO e IGTD);
        `rgb` descarta el alfa.

    Returns
    -------
    numpy.ndarray
        `float32` con forma `(1, alto, ancho)`, `(3, ...)` o `(4, ...)`.

    Raises
    ------
    ValueError
        Si `channels` no es válido o se pide `gray` de una imagen en color (p. ej. viridis, el `cmap`
        por defecto de REFINED, cuyo canal R no es monótono).
    """
    if channels not in CHANNELS:
        raise ValueError(f"channels debe ser uno de {CHANNELS}")
    if channels == "gray" and not (np.array_equal(rgba_uint8[..., 0], rgba_uint8[..., 1])
                                   and np.array_equal(rgba_uint8[..., 1], rgba_uint8[..., 2])):
        raise ValueError("La imagen no es gris (R, G y B difieren); usamos channels='rgb'")
    img = rgba_uint8.astype(np.float32) / 255.0
    if channels == "gray":
        img = img[..., :1]
    elif channels == "rgb":
        img = img[..., :3]
    return np.ascontiguousarray(np.moveaxis(img, -1, 0))


def load_tintolib_images(folder, channels: str = "gray", problem: str | None = None) -> tuple:
    """Leemos las imágenes que TINTOlib escribió en `folder`, en el orden de su CSV de rutas.

    Parameters
    ----------
    folder : str or path-like
        Carpeta pasada a `transform` o `fit_transform`.
    channels : {"gray", "rgb", "rgba"}, default "gray"
        Canales que conservamos de cada PNG (ignorado para `.npy`).
    problem : str, optional
        Nombre del CSV (`<problem>.csv`); si es `None` usamos el único CSV distinto de `features_positions.csv`.

    Returns
    -------
    images : numpy.ndarray
        `(n, canales, alto, ancho)`, `float32`. Los `.npy` se devuelven con sus valores crudos.
    routes : pandas.DataFrame
        El CSV de TINTOlib (rutas, objetivo y variables originales).

    Raises
    ------
    FileNotFoundError
        Si no encontramos el CSV de rutas.
    ValueError
        Si una ruta del CSV sale de `folder` (ruta absoluta o con `..`).
    """
    from PIL import Image

    if problem is None:
        csvs = [f for f in os.listdir(folder) if f.endswith(".csv") and f != "features_positions.csv"]
        if len(csvs) != 1:
            raise FileNotFoundError(f"No encontramos un único CSV de rutas en {folder}: {csvs}")
        csv_path = os.path.join(folder, csvs[0])
    else:
        csv_path = os.path.join(folder, f"{problem}.csv")
    routes = pd.read_csv(csv_path)
    images = []
    root = os.path.realpath(folder)
    for rel in routes["images"]:
        path = os.path.realpath(os.path.join(root, rel))
        if os.path.commonpath([root, path]) != root:
            raise ValueError(f"Ruta fuera de la carpeta de imágenes: {rel!r}")
        if path.endswith(".npy"):
            images.append(np.load(path).astype(np.float32)[None])
        else:
            images.append(rgba_to_channels(np.asarray(Image.open(path).convert("RGBA")), channels))
    return np.stack(images), routes


class ImageRenderer:
    """Convertimos filas tabulares en imágenes en memoria, replicando TINTOlib 1.4.0.

    Parameters
    ----------
    mapping : FeatureMapping
        Mapa del método (`tinto`, `igtd` o `refined`), con el filtro de TINTO o la permutación de IGTD.
    transformer : object or None, default None
        Escalador ya ajustado de TINTOlib (`image_model.transformer`, un `MinMaxScaler` por defecto).
        Si es `None`, `render` espera los datos ya escalados.
    output : {"png", "matrix"}, default "png"
        `matrix` devuelve la matriz que TINTOlib guardaría con `format="npy"`; `png` replica el PNG.
    cmap : str or None, default None
        `cmap` de TINTOlib para la salida PNG.
    channels : {"gray", "rgb", "rgba"}, default "gray"
        Canales del PNG que recibe la CNN.
    igtd_value_range : tuple of float or None, default None
        IGTD normaliza la intensidad con el mínimo y el máximo de TODO el lote transformado
        (`igtd.py:632-635`). Con `None` replicamos ese comportamiento; con `(min, max)` fijamos el rango
        para que cada imagen no dependa de las demás filas del lote. Con el `MinMaxScaler` por defecto
        ajustado en TRAIN, `(0, 1)` da exactamente las imágenes de TINTOlib sobre TRAIN.

    Raises
    ------
    ValueError
        Si el mapa es `generic` o viene de un CSV, faltan datos del método, o se pide `gray` con un
        `cmap` que no es gris.

    Examples
    --------
    >>> renderer = ImageRenderer.from_tintolib(image_model)            # doctest: +SKIP
    >>> images = renderer.render(X_train_features)                      # doctest: +SKIP
    >>> images.shape                                                    # doctest: +SKIP
    (n, 1, alto, ancho)
    """

    def __init__(self, mapping: FeatureMapping, transformer=None, output: str = "png", cmap=None,
                 channels: str = "gray", igtd_value_range=None):
        if mapping.method == "generic" or mapping.source == "csv":
            raise ValueError("Un mapa 'generic' o leído de CSV no tiene la información necesaria para renderizar; "
                             "usamos FeatureMapping.from_tintolib")
        if mapping.method == "igtd" and mapping.igtd_index is None:
            raise ValueError("IGTD necesita igtd_index para renderizar")
        if output not in OUTPUTS:
            raise ValueError(f"output debe ser uno de {OUTPUTS}")
        if channels not in CHANNELS:
            raise ValueError(f"channels debe ser uno de {CHANNELS}")
        if output == "png" and channels == "gray" and not is_gray_cmap(cmap):
            raise ValueError(f"cmap={cmap!r} no es gris: channels='gray' perdería información; usamos 'rgb'")
        self.mapping = mapping
        self.transformer = transformer
        self.output = output
        self.cmap = cmap
        self.channels = channels
        self.igtd_value_range = igtd_value_range

    @classmethod
    def from_tintolib(cls, image_model, output: str | None = None, channels: str = "gray",
                      igtd_value_range=None) -> "ImageRenderer":
        """Creamos el renderizador a partir de un objeto de TINTOlib ajustado.

        Parameters
        ----------
        image_model : TINTO, IGTD or REFINED
            Transformación ajustada; reutilizamos su mapa, su `transformer`, su `cmap` y su `format`.
        output : {"png", "matrix"} or None, default None
            Si es `None`, `png` cuando `image_model.format == "png"` y `matrix` en otro caso.
        channels : {"gray", "rgb", "rgba"}, default "gray"
        igtd_value_range : tuple of float or None, default None
            Ver la clase.

        Returns
        -------
        ImageRenderer
        """
        mapping = FeatureMapping.from_tintolib(image_model)
        if output is None:
            output = "png" if getattr(image_model, "format", "png") == "png" else "matrix"
        return cls(mapping, image_model.transformer, output, getattr(image_model, "cmap", None), channels,
                   igtd_value_range)

    def scale(self, X) -> np.ndarray:
        """Escalamos las filas con el `transformer` de TINTOlib (si lo hay).

        Parameters
        ----------
        X : pandas.DataFrame or numpy.ndarray
            Filas con las `n_features` columnas en el orden del mapa.

        Returns
        -------
        numpy.ndarray
            `(n, n_features)`, `float64`.

        Raises
        ------
        ValueError
            Si el número de columnas no coincide con el mapa.
        """
        if isinstance(X, pd.DataFrame):
            missing = [f for f in self.mapping.features if f not in X.columns]
            if missing:
                raise ValueError(f"Faltan columnas en X: {missing}")
            X = X[self.mapping.features]
        if self.transformer is not None:
            frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=self.mapping.features)
            values = self.transformer.transform(frame)
        else:
            values = np.asarray(X)
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.mapping.n_features:
            raise ValueError(f"X debe tener forma (n, {self.mapping.n_features})")
        return values

    def matrices(self, X_scaled) -> np.ndarray:
        """Construimos las matrices de TINTOlib (ya con `zoom`) para filas escaladas.

        Parameters
        ----------
        X_scaled : array-like
            `(n, n_features)` escalado.

        Returns
        -------
        numpy.ndarray
            `(n, alto, ancho)`, `float64`: lo que TINTOlib guardaría con `format="npy"`.
        """
        X = np.asarray(X_scaled, dtype=float)
        if X.ndim == 1:
            X = X[None]
        m = self.mapping
        n = X.shape[0]
        h0, w0 = m.grid_shape
        if m.method == "igtd":
            # Replicamos __generate_image_data: orden de IGTD, rango global del lote, negro = valor alto.
            data = X[:, m.igtd_index]
            low, high = (data.min(), data.max()) if self.igtd_value_range is None else self.igtd_value_range
            if high == low:
                raise ValueError("IGTD: el lote tiene un único valor (min == max); fijamos igtd_value_range")
            data = 255 - (data - low) / (high - low) * 255
            base = np.full((n, h0 * w0), 255.0)
            base[:, :data.shape[1]] = data
            base = base.reshape(n, h0, w0)
        elif m.method == "refined":
            base = np.zeros((n, h0, w0))
            base[:, m.rows, m.cols] = X
        elif m.blur_filter is None:
            base = np.zeros((n, h0, w0))
            # La asignación en orden reproduce que la última variable escrita gana la celda.
            for j in range(m.n_features):
                base[:, m.rows[j], m.cols[j]] = X[:, j]
        else:
            filt = m.blur_filter
            half = filt.shape[0] // 2
            size = filt.shape[0]
            ext = np.zeros((n, size + h0, size + w0))
            count = np.zeros_like(ext)
            for j in range(m.n_features):
                i0, j0 = m.rows[j], m.cols[j]
                patch = filt[None] * X[:, j, None, None]
                window = (slice(None), slice(i0, i0 + size), slice(j0, j0 + size))
                if m.blur_option == "mean":
                    ext[window] += patch
                    count[window] += patch > 0
                else:
                    ext[window] = np.maximum(ext[window], patch)
            if m.blur_option == "mean":
                count[count == 0] = 1
                ext = ext / count
            base = ext[:, half:half + h0, half:half + w0]
        return _repeat_zoom(base, m.zoom)

    def render_scaled(self, X_scaled) -> np.ndarray:
        """Generamos las imágenes que verá la CNN a partir de filas ya escaladas.

        Parameters
        ----------
        X_scaled : array-like
            `(n, n_features)` escalado.

        Returns
        -------
        numpy.ndarray
            `(n, canales, alto, ancho)`, `float32`.
        """
        mats = self.matrices(X_scaled)
        if self.output == "matrix":
            return mats[:, None].astype(np.float32)
        return np.stack([rgba_to_channels(encode_png_like_tintolib(mat, self.cmap), self.channels) for mat in mats])

    def render(self, X) -> np.ndarray:
        """Escalamos y generamos las imágenes de filas tabulares sin escalar.

        Parameters
        ----------
        X : pandas.DataFrame or numpy.ndarray
            Filas originales (las mismas columnas que recibió TINTOlib, sin el objetivo).

        Returns
        -------
        numpy.ndarray
            `(n, canales, alto, ancho)`, `float32`.
        """
        return self.render_scaled(self.scale(X))

    __call__ = render


class TintolibDiskRenderer:
    """Generamos imágenes llamando a `image_model.transform` sobre una carpeta temporal.

    Es la referencia exacta: usa el código de TINTOlib sin réplica. Sirve para validar
    `ImageRenderer` y como alternativa lenta si una versión futura de TINTOlib cambia sus matrices.

    Parameters
    ----------
    image_model : TINTO, IGTD or REFINED
        Transformación ajustada.
    channels : {"gray", "rgb", "rgba"}, default "gray"

    Raises
    ------
    ValueError
        Si el modelo no está ajustado o se pide `gray` con un `cmap` que no es gris.

    Notes
    -----
    `transform` de TINTOlib actualiza estado interno del modelo (carpeta, rutas de imágenes);
    restauramos `folder`, el resto queda apuntando a la carpeta temporal y la librería no lo usa.

    Examples
    --------
    >>> images = TintolibDiskRenderer(image_model).render(X_train_features)   # doctest: +SKIP
    """

    def __init__(self, image_model, channels: str = "gray"):
        if not getattr(image_model, "_fitted", False):
            raise ValueError("image_model no está ajustado")
        if channels == "gray" and getattr(image_model, "format", "png") == "png" \
                and not is_gray_cmap(getattr(image_model, "cmap", None)):
            raise ValueError("El cmap del modelo no es gris: channels='gray' perdería información; usamos 'rgb'")
        self.image_model = image_model
        self.channels = channels

    def render(self, X) -> np.ndarray:
        """Transformamos las filas con TINTOlib en una carpeta temporal y leemos las imágenes.

        Parameters
        ----------
        X : pandas.DataFrame
            Filas originales sin el objetivo.

        Returns
        -------
        numpy.ndarray
            `(n, canales, alto, ancho)`, `float32`, en el orden de `X`.
        """
        frame = pd.DataFrame(X).reset_index(drop=True).copy()
        if self.image_model.problem != "unsupervised":
            # TINTOlib toma la última columna como objetivo; añadimos uno constante que no usa.
            frame["__target__"] = 0
        # transform() cambia image_model.folder; lo restauramos para no dejarlo apuntando a la carpeta temporal.
        previous_folder = getattr(self.image_model, "folder", None)
        try:
            with tempfile.TemporaryDirectory(prefix="xai_tintolib_") as folder:
                self.image_model.transform(frame, folder)
                images, _ = load_tintolib_images(folder, self.channels, problem=self.image_model.problem)
        finally:
            self.image_model.folder = previous_folder
        return images

    __call__ = render
