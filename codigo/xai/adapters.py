"""Capa fina entre los métodos XAI y el modelo.

Los métodos solo necesitan tres operaciones, todas con arrays NumPy `(n, canales, alto, ancho)`:

- `predict(x)`: salidas del modelo `(n, n_salidas)`;
- `input_gradients(x, target)`: puntuación y gradiente respecto a la entrada;
- `layer_activations_and_gradients(x, layer, target)`: activaciones y gradientes de una capa (familia CAM).

`TorchModelAdapter` las implementa con PyTorch (importado solo al crearlo) y `CallableModelAdapter`
envuelve cualquier función de predicción para los métodos de caja negra (RISE, oclusión, permutación).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .targets import TargetSpec


class CallableModelAdapter:
    """Envolvemos una función `predict(x) -> salidas` para los métodos que no necesitan gradientes.

    Parameters
    ----------
    predict_fn : callable
        Recibe `(n, canales, alto, ancho)` `float32` y devuelve `(n, n_salidas)`.
    batch_size : int, default 256

    Examples
    --------
    >>> adapter = CallableModelAdapter(lambda x: x.reshape(len(x), -1).sum(1, keepdims=True))
    >>> adapter.predict(np.ones((2, 1, 2, 2), dtype=np.float32)).ravel().tolist()
    [4.0, 4.0]
    """

    def __init__(self, predict_fn: Callable, batch_size: int = 256):
        self.predict_fn = predict_fn
        self.batch_size = int(batch_size)

    def predict(self, x) -> np.ndarray:
        """Calculamos las salidas por lotes.

        Parameters
        ----------
        x : numpy.ndarray
            `(n, canales, alto, ancho)`.

        Returns
        -------
        numpy.ndarray
            `(n, n_salidas)`, `float64`.
        """
        x = np.asarray(x, dtype=np.float32)
        outs = [np.asarray(self.predict_fn(x[i:i + self.batch_size]), dtype=float)
                for i in range(0, len(x), self.batch_size)]
        out = np.concatenate(outs, axis=0)
        return out[:, None] if out.ndim == 1 else out

    def input_gradients(self, x, target):
        """No disponible: esta envoltura no tiene gradientes.

        Raises
        ------
        NotImplementedError
            Siempre.
        """
        raise NotImplementedError("CallableModelAdapter no calcula gradientes; usamos TorchModelAdapter")

    def layer_activations_and_gradients(self, x, layer, target):
        """No disponible: esta envoltura no tiene capas.

        Raises
        ------
        NotImplementedError
            Siempre.
        """
        raise NotImplementedError("CallableModelAdapter no expone capas; usamos TorchModelAdapter")


class TorchModelAdapter:
    """Adaptador para un `torch.nn.Module` que recibe `(n, canales, alto, ancho)`.

    Ponemos el modelo en `eval()` y nunca modificamos sus pesos. Las capas para Grad-CAM se indican
    con el nombre de `model.named_modules()` o con el propio módulo.

    Parameters
    ----------
    model : torch.nn.Module
    device : str or torch.device, default "cpu"
    batch_size : int, default 128
        Tamaño de lote para `predict` y para los gradientes.

    Raises
    ------
    ImportError
        Si PyTorch no está instalado.

    Examples
    --------
    >>> adapter = TorchModelAdapter(cnn)                                          # doctest: +SKIP
    >>> spec = resolve_target(adapter.predict(x[:1])[0], "binary")                # doctest: +SKIP
    >>> scores, grads = adapter.input_gradients(x[:1], spec)                      # doctest: +SKIP
    """

    def __init__(self, model, device="cpu", batch_size: int = 128):
        import torch

        self.torch = torch
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.batch_size = int(batch_size)

    def _tensor(self, x, requires_grad=False):
        t = self.torch.as_tensor(np.asarray(x, dtype=np.float32), device=self.device)
        return t.requires_grad_(requires_grad)

    def resolve_layer(self, layer):
        """Buscamos una capa por nombre o la aceptamos directamente.

        Parameters
        ----------
        layer : str or torch.nn.Module

        Returns
        -------
        torch.nn.Module

        Raises
        ------
        KeyError
            Si no existe una capa con ese nombre.
        """
        if isinstance(layer, str):
            modules = dict(self.model.named_modules())
            if layer not in modules:
                raise KeyError(f"No existe la capa {layer!r}; disponibles: {list(modules)[:20]}...")
            return modules[layer]
        return layer

    def predict(self, x) -> np.ndarray:
        """Calculamos las salidas del modelo sin gradientes.

        Parameters
        ----------
        x : numpy.ndarray
            `(n, canales, alto, ancho)`.

        Returns
        -------
        numpy.ndarray
            `(n, n_salidas)`, `float64`.
        """
        outs = []
        with self.torch.no_grad():
            for i in range(0, len(x), self.batch_size):
                out = self.model(self._tensor(x[i:i + self.batch_size]))
                outs.append(out.reshape(out.shape[0], -1).double().cpu().numpy())
        return np.concatenate(outs, axis=0)

    def input_gradients(self, x, target: TargetSpec | Callable):
        """Calculamos la puntuación y su gradiente respecto a cada píxel de entrada.

        Parameters
        ----------
        x : numpy.ndarray
            `(n, canales, alto, ancho)`.
        target : TargetSpec or callable
            Convierte las salidas `(n, n_salidas)` en una puntuación `(n,)` derivable.

        Returns
        -------
        scores : numpy.ndarray
            `(n,)`.
        grads : numpy.ndarray
            Misma forma que `x`, `float64`.
        """
        scores, grads = [], []
        for i in range(0, len(x), self.batch_size):
            t = self._tensor(x[i:i + self.batch_size], requires_grad=True)
            with self.torch.enable_grad():
                out = self.model(t)
                s = target(out.reshape(out.shape[0], -1))
                (g,) = self.torch.autograd.grad(s.sum(), t)
            scores.append(s.detach().double().cpu().numpy())
            grads.append(g.double().cpu().numpy())
        return np.concatenate(scores), np.concatenate(grads)

    def layer_activations_and_gradients(self, x, layer, target: TargetSpec | Callable):
        """Capturamos activaciones de una capa y el gradiente de la puntuación respecto a ellas.

        Parameters
        ----------
        x : numpy.ndarray
            `(n, canales, alto, ancho)`.
        layer : str or torch.nn.Module
            Capa cuya salida es `(n, canales', alto', ancho')`.
        target : TargetSpec or callable

        Returns
        -------
        scores : numpy.ndarray
            `(n,)`.
        activations : numpy.ndarray
            `(n, canales', alto', ancho')`.
        grads : numpy.ndarray
            Misma forma que `activations`.

        Raises
        ------
        ValueError
            Si la capa no produce un mapa 4D.
        """
        module = self.resolve_layer(layer)
        captured = {}

        def hook(_module, _inputs, output):
            captured["act"] = output

        handle = module.register_forward_hook(hook)
        try:
            scores, acts, grads = [], [], []
            for i in range(0, len(x), self.batch_size):
                captured.clear()
                # La entrada pide gradiente para que la capa tenga camino aunque los pesos estén congelados.
                with self.torch.enable_grad():
                    out = self.model(self._tensor(x[i:i + self.batch_size], requires_grad=True))
                    act = captured["act"]
                    if act.ndim != 4:
                        raise ValueError(f"La capa devuelve {tuple(act.shape)}; Grad-CAM necesita (n, c, h, w)")
                    s = target(out.reshape(out.shape[0], -1))
                    (g,) = self.torch.autograd.grad(s.sum(), act)
                scores.append(s.detach().double().cpu().numpy())
                acts.append(act.detach().double().cpu().numpy())
                grads.append(g.double().cpu().numpy())
        finally:
            handle.remove()
        return np.concatenate(scores), np.concatenate(acts), np.concatenate(grads)
