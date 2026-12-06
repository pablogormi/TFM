"""Correspondencia entre los píxeles de las imágenes de TINTOlib y las variables tabulares originales.

Este módulo es el núcleo de la librería y no depende de ningún framework de aprendizaje profundo.
Representamos cada transformación ajustada (TINTO, REFINED, IGTD) con un `FeatureMapping` que sabe:

- en qué celda de la rejilla base cae cada variable (`features_positions.csv` de TINTOlib),
- cómo se amplía esa rejilla con `zoom` (cada celda se repite en un bloque `zoom x zoom`),
- qué píxeles toca cada variable cuando TINTO aplica *blur* (el filtro circular de `tinto.py`),
- qué variables comparten celda (solapes de TINTO o de métodos con varias variables por píxel).

Todas las coordenadas siguen el convenio de NumPy: `(fila, columna)` con origen arriba a la izquierda,
el mismo que usa TINTOlib al escribir la matriz de cada imagen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

SUPPORTED_METHODS = ("tinto", "igtd", "refined", "generic")
UNITS = ("core", "footprint")


def tinto_blur_filter(distance: float, steps: int, amplification: float) -> np.ndarray:
    """Construimos el filtro circular que TINTO usa para el *blur* con `submatrix=True`.

    Replicamos `TINTO.__createFilter` (TINTOlib 1.4.0, `tinto.py:203-238`): anillos concéntricos de radio
    `distance * (paso + 1)` con intensidad `min(amplification / (pi * r^2), 1)`, rellenados de fuera
    hacia dentro, y el centro a 1.

    Parameters
    ----------
    distance : float
        Distancia del *blur* en píxeles de la rejilla base (`TINTO.distance`).
    steps : int
        Número de anillos (`TINTO.steps`).
    amplification : float
        Amplificación del *blur* (`TINTO.amplification`).

    Returns
    -------
    numpy.ndarray
        Matriz cuadrada `float64` de lado `2 * distance * steps + 1` con el centro en `distance * steps`.

    Raises
    ------
    ValueError
        Si `steps` o `distance` son negativos.

    Examples
    --------
    >>> f = tinto_blur_filter(2, 4, np.pi)
    >>> f.shape, float(f[8, 8])
    ((17, 17), 1.0)
    """
    if steps < 0 or distance < 0:
        raise ValueError("distance y steps deben ser no negativos")
    size = int(2 * distance * steps + 1)
    center = int(distance * steps)
    filt = np.zeros((size, size))
    for step in reversed(range(steps)):
        radius = int(distance * (step + 1))
        intensity = min(amplification * 1 / (np.pi * radius**2), 1)
        for i in range(max(center - radius - 1, 0), min(center + radius + 1, size)):
            for j in range(max(center - radius - 1, 0), min(center + radius + 1, size)):
                if (center - i) ** 2 + (center - j) ** 2 <= radius**2:
                    filt[i, j] = intensity
    filt[center, center] = 1
    return filt


def _repeat_zoom(array: np.ndarray, zoom: int) -> np.ndarray:
    """Ampliamos las dos últimas dimensiones repitiendo cada celda `zoom` veces, como `_img_to_file`."""
    if zoom == 1:
        return array
    return np.repeat(np.repeat(array, zoom, axis=-2), zoom, axis=-1)


@dataclass(eq=False)
class FeatureMapping:
    """Mapa entre las variables tabulares y los píxeles de la imagen generada por TINTOlib.

    Parameters
    ----------
    features : sequence of str
        Nombres de las variables en el orden de las columnas que recibe TINTOlib.
    rows, cols : array-like of int
        Celda de cada variable en la rejilla base (antes del `zoom`), como en `features_positions.csv`.
    grid_shape : tuple of int
        Tamaño `(alto, ancho)` de la rejilla base.
    zoom : int, default 1
        Factor de ampliación entero que TINTOlib aplica al guardar (`MappingMethod.zoom`).
    method : {"tinto", "igtd", "refined", "generic"}, default "generic"
        Método de TINTOlib que generó el mapa. `generic` admite cualquier `features_positions.csv`
        pero no permite renderizar imágenes.
    blur_filter : numpy.ndarray or None, default None
        Filtro de TINTO cuando el *blur* está activo (ver `tinto_blur_filter`); `None` si no hay *blur*.
    blur_option : {"mean", "maximum"} or None, default None
        Cómo resuelve TINTO los solapes del *blur*.
    igtd_index : numpy.ndarray or None, default None
        Permutación de IGTD (`index[min_id]`): la celda `k` (orden por filas) contiene la variable `igtd_index[k]`.
    source : {"manual", "tintolib", "csv"}, default "manual"
        Origen del mapa. Un mapa leído de CSV no guarda el *blur* ni la permutación, así que
        `ImageRenderer` lo rechaza.

    Attributes
    ----------
    n_features : int
        Número de variables.
    image_shape : tuple of int
        Tamaño `(alto, ancho)` de la imagen final, `grid_shape * zoom`.

    Raises
    ------
    ValueError
        Si las longitudes no coinciden, alguna celda cae fuera de la rejilla o el método no existe.

    Examples
    --------
    >>> m = FeatureMapping(["a", "b"], rows=[0, 1], cols=[1, 0], grid_shape=(2, 2), zoom=3)
    >>> m.image_shape
    (6, 6)
    >>> m.features_at(4, 1)
    ['b']
    """

    features: Sequence[str]
    rows: np.ndarray
    cols: np.ndarray
    grid_shape: tuple
    zoom: int = 1
    method: str = "generic"
    blur_filter: np.ndarray | None = None
    blur_option: str | None = None
    igtd_index: np.ndarray | None = None
    source: str = "manual"
    _core_cache: np.ndarray | None = field(default=None, repr=False, compare=False)
    _footprint_cache: np.ndarray | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        self.features = [str(f) for f in self.features]
        # Convertimos las coordenadas a enteros: TINTO las guarda como float tras np.round.
        rows = np.asarray(self.rows, dtype=float)
        cols = np.asarray(self.cols, dtype=float)
        if not (np.all(rows == np.round(rows)) and np.all(cols == np.round(cols))):
            raise ValueError("Las coordenadas de la rejilla base deben ser enteras")
        self.rows = rows.astype(int)
        self.cols = cols.astype(int)
        self.grid_shape = (int(self.grid_shape[0]), int(self.grid_shape[1]))
        self.zoom = int(self.zoom)
        if self.method not in SUPPORTED_METHODS:
            raise ValueError(f"method debe ser uno de {SUPPORTED_METHODS}, no {self.method!r}")
        if len(self.features) != len(self.rows) or len(self.rows) != len(self.cols):
            raise ValueError("features, rows y cols deben tener la misma longitud")
        if len(set(self.features)) != len(self.features):
            raise ValueError("Los nombres de las variables deben ser únicos")
        if self.zoom < 1:
            raise ValueError("zoom debe ser un entero >= 1")
        h0, w0 = self.grid_shape
        if np.any(self.rows < 0) or np.any(self.rows >= h0) or np.any(self.cols < 0) or np.any(self.cols >= w0):
            raise ValueError(f"Hay celdas fuera de la rejilla base {self.grid_shape}")
        if self.blur_filter is not None:
            self.blur_filter = np.asarray(self.blur_filter, dtype=float)
            if self.blur_filter.ndim != 2 or self.blur_filter.shape[0] != self.blur_filter.shape[1] \
                    or self.blur_filter.shape[0] % 2 == 0:
                raise ValueError("blur_filter debe ser una matriz cuadrada de lado impar")
            if self.blur_option not in ("mean", "maximum"):
                raise ValueError("blur_option debe ser 'mean' o 'maximum' cuando hay blur_filter")
        if self.igtd_index is not None:
            self.igtd_index = np.asarray(self.igtd_index, dtype=int)

    # ------------------------------------------------------------------ construcción
    @classmethod
    def from_tintolib(cls, image_model, feature_names: Iterable[str] | None = None) -> "FeatureMapping":
        """Leemos el mapa de un objeto de TINTOlib ya ajustado (`fit` o `fit_transform`).

        Parameters
        ----------
        image_model : TINTOlib.tinto.TINTO or TINTOlib.igtd.IGTD or TINTOlib.refined.REFINED
            Transformación ajustada. Usamos su `_features_mapping` (lo que escribe `features_positions.csv`)
            y los atributos que fijan el tamaño (`pixels`, `scale`, `zoom`) y el *blur*.
        feature_names : iterable of str, optional
            Nombres para sustituir los del mapa; deben tener la misma longitud.

        Returns
        -------
        FeatureMapping

        Raises
        ------
        ValueError
            Si el modelo no está ajustado o el número de nombres no coincide.
        NotImplementedError
            Si el método no es TINTO, IGTD ni REFINED, o es TINTO con `submatrix=False`.
        """
        name = type(image_model).__name__
        mapping_df = getattr(image_model, "_features_mapping", None)
        if not getattr(image_model, "_fitted", False) or mapping_df is None:
            raise ValueError(f"{name} no está ajustado: llamamos antes a fit() o fit_transform()")
        features = list(mapping_df["feature"]) if feature_names is None else list(feature_names)
        if len(features) != len(mapping_df):
            raise ValueError("feature_names no tiene la misma longitud que el mapa de TINTOlib")
        rows = mapping_df["row"].to_numpy()
        cols = mapping_df["column"].to_numpy()
        zoom = int(getattr(image_model, "zoom", 1))
        if name == "TINTO":
            if not image_model.submatrix:
                # Con submatrix=False TINTO usa otro blur (tinto.py:286-325) que no replicamos.
                raise NotImplementedError("Solo soportamos TINTO con submatrix=True (valor por defecto)")
            pixels = int(image_model.pixels)
            blur_active = image_model.distance * image_model.steps * image_model.amplification != 0
            blur_filter = None
            if blur_active:
                blur_filter = tinto_blur_filter(image_model.distance, image_model.steps, image_model.amplification)
            return cls(features, rows, cols, (pixels, pixels), zoom, "tinto", blur_filter,
                       image_model.option if blur_active else None, source="tintolib")
        if name == "IGTD":
            index = np.asarray(image_model.index[image_model.min_id, :], dtype=int)
            return cls(features, rows, cols, tuple(image_model.scale), zoom, "igtd", igtd_index=index,
                       source="tintolib")
        if name == "REFINED":
            side = int(math.ceil(math.sqrt(len(features))))
            return cls(features, rows, cols, (side, side), zoom, "refined", source="tintolib")
        raise NotImplementedError(f"Método de TINTOlib no soportado: {name}")

    @classmethod
    def from_positions_csv(cls, path, grid_shape, zoom: int = 1, method: str = "generic") -> "FeatureMapping":
        """Leemos un `features_positions.csv` de TINTOlib (columnas `feature,row,column`).

        Parameters
        ----------
        path : str or path-like
            Ruta del CSV.
        grid_shape : tuple of int
            Tamaño de la rejilla base, que el CSV no guarda.
        zoom : int, default 1
            Zoom usado al generar las imágenes.
        method : str, default "generic"
            Método de origen. Con un CSV no tenemos el filtro de TINTO ni la permutación de IGTD,
            así que el mapa resultante no sirve para renderizar.

        Returns
        -------
        FeatureMapping

        Raises
        ------
        ValueError
            Si faltan columnas.
        """
        df = pd.read_csv(path)
        missing = {"feature", "row", "column"} - set(df.columns)
        if missing:
            raise ValueError(f"Faltan columnas en {path}: {sorted(missing)}")
        return cls(df["feature"].tolist(), df["row"].to_numpy(), df["column"].to_numpy(), grid_shape, zoom, method,
                   source="csv")

    def to_frame(self) -> pd.DataFrame:
        """Devolvemos el mapa en el formato de `features_positions.csv` (`feature,row,column`).

        Returns
        -------
        pandas.DataFrame
        """
        return pd.DataFrame({"feature": self.features, "row": self.rows, "column": self.cols})

    # ------------------------------------------------------------------ geometría
    @property
    def n_features(self) -> int:
        """Número de variables del mapa."""
        return len(self.features)

    @property
    def image_shape(self) -> tuple:
        """Tamaño `(alto, ancho)` de la imagen final en píxeles."""
        return (self.grid_shape[0] * self.zoom, self.grid_shape[1] * self.zoom)

    def feature_index(self, feature) -> int:
        """Devolvemos la posición de una variable a partir de su nombre o de su índice.

        Parameters
        ----------
        feature : str or int

        Returns
        -------
        int

        Raises
        ------
        KeyError
            Si la variable no existe.
        """
        if isinstance(feature, (int, np.integer)):
            if not 0 <= int(feature) < self.n_features:
                raise KeyError(feature)
            return int(feature)
        try:
            return self.features.index(str(feature))
        except ValueError as exc:
            raise KeyError(feature) from exc

    def cell_of(self, feature) -> tuple:
        """Devolvemos la celda `(fila, columna)` de la rejilla base de una variable.

        Parameters
        ----------
        feature : str or int

        Returns
        -------
        tuple of int
        """
        i = self.feature_index(feature)
        return int(self.rows[i]), int(self.cols[i])

    def core_slice(self, feature) -> tuple:
        """Devolvemos el bloque de píxeles finales (`zoom x zoom`) de la celda central de una variable.

        Parameters
        ----------
        feature : str or int

        Returns
        -------
        tuple of slice
            `(slice_filas, slice_columnas)` para indexar una imagen `(..., alto, ancho)`.
        """
        r, c = self.cell_of(feature)
        z = self.zoom
        return slice(r * z, (r + 1) * z), slice(c * z, (c + 1) * z)

    def pixel_to_cell(self, row: int, col: int) -> tuple:
        """Pasamos un píxel de la imagen final a su celda de la rejilla base.

        Parameters
        ----------
        row, col : int
            Píxel de la imagen final.

        Returns
        -------
        tuple of int

        Raises
        ------
        IndexError
            Si el píxel cae fuera de la imagen.
        """
        h, w = self.image_shape
        if not (0 <= row < h and 0 <= col < w):
            raise IndexError(f"Píxel ({row}, {col}) fuera de la imagen {self.image_shape}")
        return row // self.zoom, col // self.zoom

    def features_at(self, row: int, col: int, unit: str = "core") -> list:
        """Listamos las variables que se pintan en un píxel de la imagen final.

        Parameters
        ----------
        row, col : int
            Píxel de la imagen final.
        unit : {"core", "footprint"}, default "core"
            `core` mira solo la celda central de cada variable; `footprint` incluye el *blur* de TINTO.

        Returns
        -------
        list of str
            Vacía si el píxel no pertenece a ninguna variable.
        """
        self.pixel_to_cell(row, col)
        weights = self.unit_weights(unit)[:, row, col]
        return [self.features[i] for i in np.flatnonzero(weights > 0)]

    def collisions(self) -> dict:
        """Agrupamos las variables que comparten celda en la rejilla base.

        TINTO puede colocar varias variables en la misma celda (`error_pos=True`); entonces ningún
        método basado en píxeles puede separarlas y todas reciben la misma importancia.

        Returns
        -------
        dict
            `{(fila, columna): [variables]}` solo para las celdas con más de una variable.
        """
        groups = {}
        for f, r, c in zip(self.features, self.rows, self.cols):
            groups.setdefault((int(r), int(c)), []).append(f)
        return {cell: fs for cell, fs in groups.items() if len(fs) > 1}

    # ------------------------------------------------------------------ máscaras
    def core_masks(self) -> np.ndarray:
        """Construimos una máscara booleana por variable con su bloque central (`zoom x zoom`).

        Returns
        -------
        numpy.ndarray
            Forma `(n_features, alto, ancho)`, `bool`.
        """
        if self._core_cache is None:
            h0, w0 = self.grid_shape
            base = np.zeros((self.n_features, h0, w0), dtype=bool)
            base[np.arange(self.n_features), self.rows, self.cols] = True
            self._core_cache = _repeat_zoom(base, self.zoom)
        return self._core_cache.copy()

    def footprint_weights(self) -> np.ndarray:
        """Construimos el peso de cada variable en cada píxel según el *blur* de TINTO.

        Sin *blur* (IGTD, REFINED o TINTO sin *blur*) coincide con `core_masks`. Con *blur* colocamos el
        filtro de TINTO centrado en la celda de la variable y recortado a la imagen, igual que
        `TINTO.__blurringFilterSubmatrix` (`tinto.py:240-284`), y después aplicamos el `zoom`.

        Returns
        -------
        numpy.ndarray
            Forma `(n_features, alto, ancho)`, `float64`, con el peso del filtro (1 en la celda central).
        """
        if self._footprint_cache is None:
            if self.blur_filter is None:
                self._footprint_cache = self.core_masks().astype(float)
            else:
                h0, w0 = self.grid_shape
                filt = self.blur_filter
                half = filt.shape[0] // 2
                base = np.zeros((self.n_features, h0, w0))
                for i, (r, c) in enumerate(zip(self.rows, self.cols)):
                    r0, r1 = max(r - half, 0), min(r + half + 1, h0)
                    c0, c1 = max(c - half, 0), min(c + half + 1, w0)
                    base[i, r0:r1, c0:c1] = filt[r0 - r + half:r1 - r + half, c0 - c + half:c1 - c + half]
                self._footprint_cache = _repeat_zoom(base, self.zoom)
        return self._footprint_cache.copy()

    def unit_weights(self, unit: str = "core") -> np.ndarray:
        """Devolvemos los pesos por variable de la unidad pedida.

        Parameters
        ----------
        unit : {"core", "footprint"}, default "core"

        Returns
        -------
        numpy.ndarray
            Forma `(n_features, alto, ancho)`, `float64`.

        Raises
        ------
        ValueError
            Si la unidad no existe.
        """
        if unit == "core":
            return self.core_masks().astype(float)
        if unit == "footprint":
            return self.footprint_weights()
        raise ValueError(f"unit debe ser uno de {UNITS}")

    def partition(self, unit: str = "core") -> np.ndarray:
        """Repartimos cada píxel entre las variables que lo pintan, con pesos que suman 1.

        Así, sumar un mapa de atribución con esta partición conserva la masa total de los píxeles
        cubiertos (propiedad que necesita la completitud de Integrated Gradients). Las variables que
        comparten celda se reparten el píxel a partes iguales; con *blur* el reparto es proporcional
        al peso del filtro.

        Parameters
        ----------
        unit : {"core", "footprint"}, default "core"

        Returns
        -------
        numpy.ndarray
            Forma `(n_features, alto, ancho)`; en cada píxel la suma es 1 si está cubierto y 0 si no.
        """
        weights = self.unit_weights(unit)
        total = weights.sum(axis=0, keepdims=True)
        return np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)

    def responsibility(self, x_scaled) -> np.ndarray:
        """Calculamos, para una fila concreta, qué parte de cada píxel produce cada variable.

        Es el reparto exacto de TINTOlib para esa muestra: con *blur* `maximum` el píxel pertenece a la
        variable cuyo `valor * filtro` es máximo (empates a partes iguales), con `mean` se reparte en
        proporción a `valor * filtro`, y sin *blur* gana la última variable escrita en la celda
        (`tinto.py:353-355`). Los píxeles de la huella donde ninguna variable aporta (todas valen 0)
        se reparten con `partition("footprint")`. En IGTD y REFINED coincide con `partition("core")`.
        Con `mean` y valores escalados negativos (filas fuera del rango de TRAIN) algún peso puede salir
        de `[0, 1]`, aunque la suma por píxel sigue siendo 1.

        Parameters
        ----------
        x_scaled : array-like of float
            Fila tabular ya escalada por el `transformer` de TINTOlib, con `n_features` valores.

        Returns
        -------
        numpy.ndarray
            Forma `(n_features, alto, ancho)`, suma por píxel 1 o 0.

        Raises
        ------
        ValueError
            Si la fila no tiene `n_features` valores.
        """
        x = np.asarray(x_scaled, dtype=float).reshape(-1)
        if x.size != self.n_features:
            raise ValueError(f"Esperábamos {self.n_features} valores y llegan {x.size}")
        if self.method != "tinto":
            return self.partition("core")
        h0, w0 = self.grid_shape
        if self.blur_filter is None:
            # Sin blur la última variable escrita en cada celda es la que queda en la imagen.
            base = np.zeros((self.n_features, h0, w0))
            owner = {}
            for i, (r, c) in enumerate(zip(self.rows, self.cols)):
                owner[(r, c)] = i
            for (r, c), i in owner.items():
                base[i, r, c] = 1.0
            return _repeat_zoom(base, self.zoom)
        z = self.zoom
        static = self.partition("footprint")[:, ::z, ::z]
        contrib = self.footprint_weights()[:, ::z, ::z] * x[:, None, None]
        if self.blur_option == "maximum":
            best = contrib.max(axis=0, keepdims=True)
            winners = (contrib == best) & (best > 0)
            base = winners / np.maximum(winners.sum(axis=0, keepdims=True), 1)
        else:
            total = contrib.sum(axis=0, keepdims=True)
            base = np.divide(contrib, total, out=np.zeros_like(contrib), where=total != 0)
        # Donde ninguna variable aporta (valores 0), el píxel vale 0 pero sigue en la huella: lo repartimos
        # con la partición estática para no perder atribución.
        orphan = base.sum(axis=0) == 0
        base[:, orphan] = static[:, orphan]
        return _repeat_zoom(base, z)

    def label_map(self, unit: str = "core") -> tuple:
        """Asignamos a cada píxel un identificador de grupo, el formato de `feature_mask` de Captum.

        Las variables que comparten celda forman un único grupo. Con `footprint` cada píxel va a la
        variable de mayor peso del filtro (el centro más cercano); los empates van al grupo de la
        primera variable.

        Parameters
        ----------
        unit : {"core", "footprint"}, default "core"

        Returns
        -------
        labels : numpy.ndarray
            Forma `(alto, ancho)`, `int64`; `-1` en los píxeles que no pertenecen a ninguna variable.
        groups : list of list of str
            `groups[k]` son las variables del grupo `k`.
        """
        cell_groups = {}
        for i, (r, c) in enumerate(zip(self.rows, self.cols)):
            cell_groups.setdefault((int(r), int(c)), []).append(i)
        group_of_feature = np.empty(self.n_features, dtype=np.int64)
        groups = []
        for k, members in enumerate(cell_groups.values()):
            group_of_feature[members] = k
            groups.append([self.features[i] for i in members])
        weights = self.unit_weights(unit)
        best = weights.argmax(axis=0)
        labels = np.where(weights.max(axis=0) > 0, group_of_feature[best], -1).astype(np.int64)
        return labels, groups
