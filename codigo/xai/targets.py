"""Selección de la puntuación escalar que explicamos (clasificación binaria, multiclase y regresión).

Equivale a `resolve_target_score` de Joel (`xai/ViTProcessor.py`), pero separamos dos pasos:

1. `resolve_target` decide UNA vez, con la salida de la imagen original, qué salida explicamos.
2. `TargetSpec.score` aplica esa elección fija a cualquier lote de salidas (imágenes perturbadas,
   puntos del camino de IG...). Funciona igual con `numpy.ndarray` y con `torch.Tensor`, porque solo
   usa indexado, producto, suma y `abs`, así que sirve también para derivar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TASKS = ("binary", "multiclass", "regression")
KINDS = ("output", "neg_abs_error", "neg_abs_change")


@dataclass(frozen=True)
class TargetSpec:
    """Puntuación escalar fija que explicamos: `sign * salida[:, index] + offset` o un error absoluto.

    Parameters
    ----------
    task : {"binary", "multiclass", "regression"}
    index : int
        Columna de la salida del modelo.
    sign : float, default 1.0
    offset : float, default 0.0
        Con probabilidades binarias, la clase 0 es `1 - p`: `sign=-1`, `offset=1`.
    kind : {"output", "neg_abs_error", "neg_abs_change"}, default "output"
        `neg_abs_error` es `-|salida - reference|` con el valor real; `neg_abs_change` usa como
        referencia la predicción original (criterio de Joel para perturbar en regresión).
    reference : float or None, default None
        Valor de referencia de los dos tipos de error.
    name : str, default ""
        Nombre legible (`class1`, `prediction_0`...).
    class_index : int or None, default None
        Clase explicada en clasificación.

    Raises
    ------
    ValueError
        Si `task` o `kind` no son válidos, o falta `reference`.
    """

    task: str
    index: int
    sign: float = 1.0
    offset: float = 0.0
    kind: str = "output"
    reference: float | None = None
    name: str = ""
    class_index: int | None = None

    def __post_init__(self):
        if self.task not in TASKS:
            raise ValueError(f"task debe ser uno de {TASKS}")
        if self.kind not in KINDS:
            raise ValueError(f"kind debe ser uno de {KINDS}")
        if self.kind != "output" and self.reference is None:
            raise ValueError(f"kind={self.kind!r} necesita reference")

    def score(self, outputs):
        """Calculamos la puntuación de cada fila de un lote de salidas.

        Parameters
        ----------
        outputs : numpy.ndarray or torch.Tensor
            `(n, n_salidas)` o `(n,)`.

        Returns
        -------
        numpy.ndarray or torch.Tensor
            `(n,)`, del mismo tipo que `outputs`.
        """
        out = outputs[:, self.index] if outputs.ndim > 1 else outputs
        if self.kind == "output":
            return out * self.sign + self.offset
        return -abs(out - self.reference)

    __call__ = score

    def as_change(self, original_score: float) -> "TargetSpec":
        """Devolvemos la versión `neg_abs_change` para perturbar en regresión, como Joel.

        Parameters
        ----------
        original_score : float
            Predicción sobre la imagen original.

        Returns
        -------
        TargetSpec
        """
        return TargetSpec(self.task, self.index, kind="neg_abs_change", reference=float(original_score),
                          name=f"neg_abs_change_{self.index}")


def resolve_target(outputs, task: str, target="predicted", y_true=None, output_kind: str = "logits") -> TargetSpec:
    """Decidimos qué puntuación explicamos a partir de la salida de UNA imagen original.

    Parameters
    ----------
    outputs : array-like
        Salida del modelo para la imagen original, `(n_salidas,)` o `(1, n_salidas)`.
    task : {"binary", "multiclass", "regression"}
        En `binary` admitimos una salida (logit o probabilidad de la clase 1) o dos (se tratan como multiclase).
    target : {"predicted", "true", "prediction", "error"} or int, default "predicted"
        - Clasificación: `predicted` (clase predicha), `true` (necesita `y_true`) o el índice de la clase.
        - Regresión: `prediction` / `predicted` (la salida), `error` (`-|f - y_true|`) o el índice de salida.
    y_true : float or int, optional
        Etiqueta o valor real.
    output_kind : {"logits", "probabilities"}, default "logits"
        Solo afecta a la clasificación binaria con una salida: umbral 0 o 0.5 y cómo se puntúa la clase 0.
        Recomendamos explicar logits (sin saturación de la sigmoide).

    Returns
    -------
    TargetSpec

    Raises
    ------
    ValueError
        Si faltan datos o los valores no son válidos.

    Examples
    --------
    >>> resolve_target(np.array([-1.2]), "binary").name
    'class0'
    >>> resolve_target(np.array([0.1, 2.0, -1.0]), "multiclass").index
    1
    """
    if task not in TASKS:
        raise ValueError(f"task debe ser uno de {TASKS}")
    if output_kind not in ("logits", "probabilities"):
        raise ValueError("output_kind debe ser 'logits' o 'probabilities'")
    out = np.asarray(outputs, dtype=float).reshape(-1)
    if task == "binary" and out.size == 1:
        threshold = 0.0 if output_kind == "logits" else 0.5
        if target == "predicted":
            cls = int(out[0] >= threshold)
        elif target == "true":
            if y_true is None:
                raise ValueError("target='true' necesita y_true")
            cls = int(y_true)
        else:
            cls = int(target)
        if cls not in (0, 1):
            raise ValueError("En binaria la clase debe ser 0 o 1")
        if cls == 1:
            return TargetSpec(task, 0, name="class1", class_index=1)
        offset = 0.0 if output_kind == "logits" else 1.0
        return TargetSpec(task, 0, sign=-1.0, offset=offset, name="class0", class_index=0)
    if task in ("binary", "multiclass"):
        if target == "predicted":
            cls = int(np.argmax(out))
        elif target == "true":
            if y_true is None:
                raise ValueError("target='true' necesita y_true")
            cls = int(y_true)
        else:
            cls = int(target)
        if not 0 <= cls < out.size:
            raise ValueError(f"Clase {cls} fuera de las {out.size} salidas")
        return TargetSpec(task, cls, name=f"class{cls}", class_index=cls)
    # Regresión
    index = int(target) if isinstance(target, (int, np.integer)) else 0
    if not 0 <= index < out.size:
        raise ValueError(f"Salida {index} fuera de las {out.size} salidas")
    if target == "error":
        if y_true is None:
            raise ValueError("target='error' necesita y_true")
        return TargetSpec(task, index, kind="neg_abs_error", reference=float(y_true),
                          name=f"neg_abs_error_{index}")
    if target not in ("prediction", "predicted") and not isinstance(target, (int, np.integer)):
        raise ValueError(f"target no válido para regresión: {target!r}")
    return TargetSpec(task, index, name=f"prediction_{index}")
