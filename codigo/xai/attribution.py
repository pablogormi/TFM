"""Métodos de explicación que consultan el modelo a través de un adaptador (`adapters.py`).

- Integrated Gradients y Expected Gradients (gradientes respecto a la entrada).
- Grad-CAM, HiResCAM y Layer-CAM (activaciones y gradientes de una capa convolucional).
- RISE (caja negra, máscaras aleatorias).
- Oclusión por variable en la imagen y oclusión tabular (rehaciendo la imagen con TINTOlib).
- Curvas de borrado e inserción para evaluar un ranking de variables.

Cada método explica UNA imagen `(canales, alto, ancho)` o `(1, canales, alto, ancho)` y una
`TargetSpec` fija (ver `targets.resolve_target`). Los mapas por píxel se pasan a variables con
`aggregation.aggregate_to_features`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .aggregation import resize_map
from .mapping import FeatureMapping
from .masks import apply_masks, feature_occlusion_masks
from .targets import TargetSpec

CAM_VARIANTS = ("gradcam", "hirescam", "layercam")


def _single(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 3:
        x = x[None]
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError("Explicamos una sola imagen: forma (canales, alto, ancho) o (1, canales, alto, ancho)")
    return x


def _baseline_like(baseline, x) -> np.ndarray:
    b = np.asarray(baseline, dtype=np.float32)
    b = b[None] if b.ndim == 3 else b
    return np.broadcast_to(b, x.shape).astype(np.float32)


@dataclass
class IGResult:
    """Resultado de Integrated Gradients o Expected Gradients.

    Attributes
    ----------
    attributions : numpy.ndarray
        `(canales, alto, ancho)`.
    score_input : float
        Puntuación de la imagen explicada.
    score_baseline : float
        Puntuación de la referencia (media sobre referencias en Expected Gradients).
    completeness_gap : float
        `suma(atribuciones) - (score_input - score_baseline)`; debería ser ~0.
    sample_gaps : numpy.ndarray or None
        Solo en Expected Gradients: el término de completitud de cada muestra, cuya media es
        `completeness_gap`; sirve para comprobar la completitud con su error estándar.
    """

    attributions: np.ndarray
    score_input: float
    score_baseline: float
    completeness_gap: float
    sample_gaps: np.ndarray | None = None

    @property
    def relative_gap(self) -> float:
        """Error de completitud relativo a `|score_input - score_baseline|`."""
        return abs(self.completeness_gap) / (abs(self.score_input - self.score_baseline) + 1e-12)


def integrated_gradients(adapter, x, baseline, target: TargetSpec, n_steps: int = 64,
                         method: str = "trapezoid") -> IGResult:
    """Calculamos Integrated Gradients (Sundararajan et al., 2017) sobre la recta referencia → imagen.

    `IG_i = (x_i - b_i) * integral_0^1 dF/dx_i(b + a (x - b)) da`. Comprobamos la completitud:
    la suma de atribuciones debe igualar `F(x) - F(b)`.

    Parameters
    ----------
    adapter : TorchModelAdapter
        Cualquier objeto con `input_gradients(x, target)`.
    x : numpy.ndarray
        Imagen `(canales, alto, ancho)` o `(1, canales, alto, ancho)`.
    baseline : numpy.ndarray
        Referencia con la forma de `x` (por ejemplo `masks.mean_baseline` de TRAIN).
    target : TargetSpec
        Puntuación fija; en regresión usamos `prediction` (el error absoluto no es derivable en x).
    n_steps : int, default 64
    method : {"trapezoid", "gausslegendre"}, default "trapezoid"
        `trapezoid` es el de Joel; `gausslegendre` es el de Captum y converge antes en funciones suaves.

    Returns
    -------
    IGResult

    Raises
    ------
    ValueError
        Si `method` o `n_steps` no son válidos.
    """
    x = _single(x)
    b = _baseline_like(baseline, x)
    if n_steps < 1:
        raise ValueError("n_steps debe ser >= 1")
    if method == "trapezoid":
        alphas = np.linspace(0.0, 1.0, n_steps + 1)
        weights = np.full(n_steps + 1, 1.0 / n_steps)
        weights[[0, -1]] *= 0.5
    elif method == "gausslegendre":
        nodes, w = np.polynomial.legendre.leggauss(n_steps)
        alphas, weights = (nodes + 1) / 2, w / 2
    else:
        raise ValueError("method debe ser 'trapezoid' o 'gausslegendre'")
    path = b + alphas[:, None, None, None].astype(np.float32) * (x - b)
    _, grads = adapter.input_gradients(path.astype(np.float32), target)
    avg_grad = np.tensordot(weights, grads, axes=(0, 0))
    attributions = (x[0] - b[0]).astype(float) * avg_grad
    end_scores = adapter.predict(np.concatenate([x, b]))
    fx, fb = (float(s) for s in target.score(end_scores))
    return IGResult(attributions, fx, fb, float(attributions.sum() - (fx - fb)))


def expected_gradients(adapter, x, reference_images, target: TargetSpec, n_samples: int = 200,
                       rng=None) -> IGResult:
    """Calculamos Expected Gradients (Erion et al., 2021): IG promediado sobre referencias de TRAIN.

    Cada muestra toma una referencia `b` de `reference_images` y un `a ~ U(0, 1)`, y acumula
    `(x - b) * dF/dx(b + a (x - b))`. La completitud se cumple en esperanza: la suma de atribuciones
    tiende a `F(x) - media(F(b))`.

    Parameters
    ----------
    adapter : TorchModelAdapter
    x : numpy.ndarray
        Imagen a explicar.
    reference_images : numpy.ndarray
        `(n_ref, canales, alto, ancho)` solo de TRAIN.
    target : TargetSpec
    n_samples : int, default 200
    rng : numpy.random.Generator or int, optional

    Returns
    -------
    IGResult
        `score_baseline` es la media de `F` sobre las referencias muestreadas.
    """
    x = _single(x)
    refs = np.asarray(reference_images, dtype=np.float32)
    rng = np.random.default_rng(rng)
    idx = rng.integers(0, len(refs), n_samples)
    alphas = rng.random(n_samples).astype(np.float32)
    b = refs[idx]
    points = b + alphas[:, None, None, None] * (x - b)
    _, grads = adapter.input_gradients(points, target)
    per_sample = (x - b).astype(float) * grads
    attributions = per_sample.mean(axis=0)
    fx = float(target.score(adapter.predict(x))[0])
    fbs = np.asarray(target.score(adapter.predict(b)), dtype=float)
    gaps = per_sample.reshape(n_samples, -1).sum(axis=1) - (fx - fbs)
    return IGResult(attributions, fx, float(fbs.mean()), float(attributions.sum() - (fx - fbs.mean())), gaps)


@dataclass
class CAMResult:
    """Resultado de la familia Grad-CAM.

    Attributes
    ----------
    layer_map : numpy.ndarray
        Mapa con la resolución de la capa `(alto', ancho')`.
    heatmap : numpy.ndarray
        Mapa ampliado al tamaño de la imagen `(alto, ancho)`.
    score : float
        Puntuación explicada.
    """

    layer_map: np.ndarray
    heatmap: np.ndarray
    score: float


def grad_cam(adapter, x, layer, target: TargetSpec, variant: str = "gradcam", relu: bool = True,
             resize_mode: str | None = None) -> CAMResult:
    """Calculamos Grad-CAM (Selvaraju et al., 2017), HiResCAM (Draelos y Carin, 2020) o Layer-CAM (Jiang et al., 2021).

    Con activaciones `A_k` y gradientes `G_k` de la capa:

    - `gradcam`: `sum_k media(G_k) * A_k`;
    - `hirescam`: `sum_k G_k * A_k` (sin promediar, fiel a la puntuación en capas finales lineales);
    - `layercam`: `sum_k ReLU(G_k) * A_k`.

    Parameters
    ----------
    adapter : TorchModelAdapter
    x : numpy.ndarray
        Imagen a explicar.
    layer : str or torch.nn.Module
        Capa convolucional (nombre de `named_modules()`).
    target : TargetSpec
    variant : {"gradcam", "hirescam", "layercam"}, default "gradcam"
    relu : bool, default True
        Aplicamos ReLU al mapa. En regresión conviene `False` para no perder la evidencia negativa.
    resize_mode : {"nearest", "bilinear"} or None, default None
        Con `None` usamos `nearest` si el tamaño de la imagen es múltiplo del mapa y `bilinear` si no.

    Returns
    -------
    CAMResult

    Raises
    ------
    ValueError
        Si `variant` no es válido.
    """
    if variant not in CAM_VARIANTS:
        raise ValueError(f"variant debe ser uno de {CAM_VARIANTS}")
    x = _single(x)
    scores, acts, grads = adapter.layer_activations_and_gradients(x, layer, target)
    a, g = acts[0], grads[0]
    if variant == "gradcam":
        cam = np.tensordot(g.mean(axis=(1, 2)), a, axes=(0, 0))
    elif variant == "hirescam":
        cam = (g * a).sum(axis=0)
    else:
        cam = (np.maximum(g, 0) * a).sum(axis=0)
    if relu:
        cam = np.maximum(cam, 0)
    shape = x.shape[2:]
    if resize_mode is None:
        resize_mode = "nearest" if shape[0] % cam.shape[0] == 0 and shape[1] % cam.shape[1] == 0 else "bilinear"
    return CAMResult(cam, resize_map(cam, shape, resize_mode), float(scores[0]))


@dataclass
class RISEResult:
    """Resultado de RISE.

    Attributes
    ----------
    saliency : numpy.ndarray
        `(alto, ancho)`: `sum_i s_i m_i / (n * p_keep)` como Petsiuk et al.
    scores : numpy.ndarray
        Puntuación de cada imagen enmascarada `(n_masks,)`.
    """

    saliency: np.ndarray
    scores: np.ndarray


def rise(adapter, x, masks, baseline, target: TargetSpec, p_keep: float) -> RISEResult:
    """Calculamos el mapa de RISE con máscaras dadas (`masks.rise_grid_masks` o `rise_feature_masks`).

    Parameters
    ----------
    adapter : object
        Cualquier objeto con `predict`.
    x : numpy.ndarray
        Imagen a explicar.
    masks : numpy.ndarray
        `(n_masks, alto, ancho)`.
    baseline : numpy.ndarray
        Relleno de lo enmascarado (referencia de TRAIN o constante).
    target : TargetSpec
        En regresión Joel usaba `target.as_change(prediccion)`.
    p_keep : float
        Probabilidad usada al generar las máscaras.

    Returns
    -------
    RISEResult
    """
    x = _single(x)
    m = np.asarray(masks, dtype=np.float32)
    scores = np.empty(len(m))
    batch = 256
    for i in range(0, len(m), batch):
        scores[i:i + batch] = target.score(adapter.predict(apply_masks(x, m[i:i + batch], baseline)))
    saliency = np.tensordot(scores, m, axes=(0, 0)) / (len(m) * p_keep)
    return RISEResult(saliency, scores)


def rise_feature_importance(scores, keep, groups, p_keep: float, order=None) -> pd.DataFrame:
    """Pasamos las puntuaciones de RISE con máscaras por variable a una importancia por variable.

    Parameters
    ----------
    scores : numpy.ndarray
        `RISEResult.scores`.
    keep : numpy.ndarray
        `(n_masks, n_grupos)` de `rise_feature_masks`.
    groups : list of list of str
        Variables de cada grupo.
    p_keep : float
    order : sequence of str, optional
        Orden de las filas (por ejemplo `mapping.features`); por defecto, el de los grupos.

    Returns
    -------
    pandas.DataFrame
        Indexado por variable, con `rise` (`sum_i s_i k_i / (n p)`, el estimador del paper original) y
        `kept_minus_dropped` (media de puntuación con el grupo conservado menos con el grupo oculto).
        Este último no tiene en cuenta la puntuación media, de manera que es más fácil comparar entre
        variables.
    """
    s = np.asarray(scores, dtype=float)
    k = np.asarray(keep, dtype=bool)
    rows = {}
    for g, members in enumerate(groups):
        kept = s[k[:, g]]
        dropped = s[~k[:, g]]
        diff = (kept.mean() if kept.size else np.nan) - (dropped.mean() if dropped.size else np.nan)
        petsiuk = float((s * k[:, g]).sum() / (len(s) * p_keep))
        for f in members:
            rows[f] = {"rise": petsiuk, "kept_minus_dropped": float(diff), "group": g}
    df = pd.DataFrame.from_dict(rows, orient="index")
    return df if order is None else df.loc[list(order)]


def feature_occlusion(adapter, x, mapping: FeatureMapping, baseline, target: TargetSpec,
                      unit: str = "core") -> pd.Series:
    """Ocultamos los píxeles de cada variable con la referencia y medimos la caída de la puntuación.

    Parameters
    ----------
    adapter : object
        Cualquier objeto con `predict`.
    x : numpy.ndarray
        Imagen a explicar.
    mapping : FeatureMapping
    baseline : numpy.ndarray
        Relleno de los píxeles ocultos.
    target : TargetSpec
    unit : {"core", "footprint"}, default "core"

    Returns
    -------
    pandas.Series
        `score(x) - score(x con la variable oculta)` por variable. Las variables que comparten celda
        reciben el mismo valor.
    """
    x = _single(x)
    masks = feature_occlusion_masks(mapping, unit)
    occluded = apply_masks(x, masks, baseline)
    s0 = float(target.score(adapter.predict(x))[0])
    s = np.asarray(target.score(adapter.predict(occluded)), dtype=float)
    return pd.Series(s0 - s, index=mapping.features, dtype=float)


def tabular_occlusion(adapter, renderer, x_row, reference_row, target: TargetSpec) -> pd.Series:
    """Sustituimos cada variable por su valor de referencia en la TABLA y rehacemos la imagen.

    Es la oclusión más fiel para TINTO con *blur* o con solapes: TINTOlib vuelve a pintar la imagen y
    no hace falta decidir a quién pertenece cada píxel.

    Parameters
    ----------
    adapter : object
        Cualquier objeto con `predict`.
    renderer : ImageRenderer
    x_row : pandas.DataFrame
        Una fila original (sin escalar).
    reference_row : pandas.Series or pandas.DataFrame
        Valores de referencia por variable (por ejemplo la media o la mediana de TRAIN).
    target : TargetSpec

    Returns
    -------
    pandas.Series
        `score(x) - score(x con la variable en su referencia)`.

    Raises
    ------
    ValueError
        Si `x_row` no es una única fila, o el renderizador es IGTD sin `igtd_value_range` (el lote
        pequeño de variantes cambiaría la normalización de la imagen).
    """
    if len(x_row) != 1:
        raise ValueError("x_row debe ser un DataFrame de una fila")
    if renderer.mapping.method == "igtd" and renderer.igtd_value_range is None:
        raise ValueError("Con IGTD fijamos igtd_value_range en el renderizador (p. ej. (0, 1))")
    features = renderer.mapping.features
    ref = reference_row.iloc[0] if isinstance(reference_row, pd.DataFrame) else reference_row
    variants = pd.concat([x_row[features]] * (len(features) + 1), ignore_index=True).astype(float)
    for j, f in enumerate(features, start=1):
        variants.loc[j, f] = ref[f]
    scores = np.asarray(target.score(adapter.predict(renderer.render(variants))), dtype=float)
    return pd.Series(scores[0] - scores[1:], index=features, dtype=float)


def deletion_insertion_curves(adapter, x, mapping: FeatureMapping, ranking, baseline, target: TargetSpec,
                              unit: str = "core") -> pd.DataFrame:
    """Borramos (o insertamos) variables en el orden del ranking y medimos la puntuación.

    Es la evaluación de fidelidad de Joel llevada a variables: un buen ranking hace caer la puntuación
    pronto al borrar (AUC baja) y subir pronto al insertar desde la referencia (AUC alta).

    Parameters
    ----------
    adapter : object
        Cualquier objeto con `predict`.
    x : numpy.ndarray
        Imagen a explicar.
    mapping : FeatureMapping
    ranking : sequence of str
        Variables de más a menos importante (todas o un subconjunto).
    baseline : numpy.ndarray
    target : TargetSpec
    unit : {"core", "footprint"}, default "core"

    Returns
    -------
    pandas.DataFrame
        Columnas `k`, `fraction`, `deletion`, `insertion`; `df.attrs` guarda `deletion_auc` e `insertion_auc`.
    """
    x = _single(x)
    weights = mapping.unit_weights(unit) > 0
    order = [mapping.feature_index(f) for f in ranking]
    hidden = np.zeros(mapping.image_shape, dtype=bool)
    masks = [np.ones(mapping.image_shape, dtype=np.float32)]
    for i in order:
        hidden |= weights[i]
        masks.append((~hidden).astype(np.float32))
    masks = np.stack(masks)
    deletion = np.asarray(target.score(adapter.predict(apply_masks(x, masks, baseline))), dtype=float)
    insertion_masks = 1.0 - masks
    # En inserción partimos de la referencia y añadimos los píxeles de las variables en orden; el fondo
    # (píxeles sin variable) se queda como en x en ambas curvas, para que solo cambien las variables.
    insertion_masks[:, ~weights.any(axis=0)] = 1.0
    insertion = np.asarray(target.score(adapter.predict(apply_masks(x, insertion_masks, baseline))), dtype=float)
    k = np.arange(len(order) + 1)
    df = pd.DataFrame({"k": k, "fraction": k / max(len(order), 1), "deletion": deletion, "insertion": insertion})
    df.attrs["deletion_auc"] = float(np.trapezoid(deletion, df["fraction"]))
    df.attrs["insertion_auc"] = float(np.trapezoid(insertion, df["fraction"]))
    return df
