"""Comprobaciones de regresión de los hallazgos de la revisión adversarial (F1-F10 de code-review.md).

Ejecución: python codigo/xai/tests/check_review_regressions.py
"""

import os
import tempfile

import numpy as np
import pandas as pd
import torch
from _common import Checker, load_cmc_train
from torch import nn

from xai import (FeatureMapping, ImageRenderer, TintolibDiskRenderer, TorchModelAdapter, aggregate_to_features,
                 grad_cam, load_tintolib_images, resolve_target, tabular_mean_baseline, tabular_occlusion,
                 tinto_blur_filter, unassigned_mass)
from xai.rendering import is_gray_cmap

c = Checker("check_review_regressions")

# F1: responsibility no pierde atribución en píxeles donde todas las variables valen 0.
m = FeatureMapping(["a", "b"], [0, 4], [0, 4], (5, 5), method="tinto", blur_filter=tinto_blur_filter(1, 2, np.pi), blur_option="maximum")
attr = np.ones((5, 5))
for x in ([0.0, 1.0], [0.0, 0.0]):
    resp = m.responsibility(x)
    agg = aggregate_to_features(attr, m, weights=resp)
    total = agg.sum() + unassigned_mass(attr, m, unit="footprint")
    c.check(f"F1 responsibility conserva la masa con x={x}", np.isclose(total, 25.0), f"{agg.to_dict()} total={total}")

# F2: gris solo con cmap gris.
c.check("F2 is_gray_cmap", is_gray_cmap("gray") and is_gray_cmap("binary") and not is_gray_cmap("viridis")
        and not is_gray_cmap(None), "")
try:
    ImageRenderer(FeatureMapping(["a"], [0], [0], (1, 1), method="refined"), output="png", cmap="viridis",
                  channels="gray")
    c.check("F2 gray con viridis lanza ValueError", False, "no lanzó")
except ValueError as exc:
    c.check("F2 gray con viridis lanza ValueError", True, str(exc)[:80])

import matplotlib

c.check("R2-1 is_gray_cmap acepta objetos Colormap", is_gray_cmap(matplotlib.colormaps["gray"])
        and not is_gray_cmap(matplotlib.colormaps["viridis"]), "")
ImageRenderer(FeatureMapping(["a"], [0], [0], (1, 1), method="refined"), output="png",
              cmap=matplotlib.colormaps["gray"], channels="gray")
c.check("R2-1 ImageRenderer con Colormap gris como objeto", True, "")

# F3: Grad-CAM con pesos congelados.
net = nn.Sequential(nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(128, 3))
for p in net.parameters():
    p.requires_grad_(False)
xin = np.random.default_rng(0).random((1, 1, 8, 8)).astype(np.float32)
adapter = TorchModelAdapter(net)
spec = resolve_target(adapter.predict(xin)[0], "multiclass")
try:
    res = grad_cam(adapter, xin, "0", spec)
    c.check("F3 Grad-CAM con pesos congelados", res.heatmap.shape == (8, 8), "")
except RuntimeError as exc:
    c.check("F3 Grad-CAM con pesos congelados", False, str(exc)[:80])
with torch.no_grad():
    try:
        grad_cam(adapter, xin, "0", spec)
        c.check("F3 Grad-CAM dentro de torch.no_grad()", True, "")
    except RuntimeError as exc:
        c.check("F3 Grad-CAM dentro de torch.no_grad()", False, str(exc)[:80])

# F4 y F9: TINTOlib no supervisado y carpeta restaurada.
from TINTOlib.tinto import TINTO

data, target, _ = load_cmc_train()
features = [f for f in data.columns if f != target]
unsup = TINTO(problem="unsupervised", pixels=10, format="npy")
unsup.fit(data[features])
unsup.folder = "carpeta_original"
disk = TintolibDiskRenderer(unsup).render(data[features].iloc[:5])
mem = ImageRenderer.from_tintolib(unsup).render(data[features].iloc[:5])
c.check("F4 TintolibDiskRenderer con problem='unsupervised'", np.array_equal(disk, mem), f"forma {disk.shape}")
c.check("F9 TintolibDiskRenderer restaura image_model.folder", unsup.folder == "carpeta_original", unsup.folder)

# R2-3: TintolibDiskRenderer rechaza gray con viridis antes de renderizar.

try:
    TintolibDiskRenderer(type("Fitted", (), {"_fitted": True, "format": "png", "cmap": "viridis"})())
    c.check("R2-3 TintolibDiskRenderer rechaza gray con viridis", False, "no lanzó")
except ValueError:
    c.check("R2-3 TintolibDiskRenderer rechaza gray con viridis", True, "")

# F5: IGTD necesita rango fijo en los métodos de lote pequeño; (0, 1) reproduce TINTOlib sobre TRAIN.
from TINTOlib.igtd import IGTD

igtd = IGTD(problem="classification", scale=[4, 4], max_step=500, val_step=100, format="npy")
igtd.fit(data)
free = ImageRenderer.from_tintolib(igtd)
for fn, args in (("tabular_occlusion", (adapter, free, data[features].iloc[[0]], data[features].median(), spec)),
                 ("tabular_mean_baseline", (free, data[features]))):
    try:
        (tabular_occlusion if fn == "tabular_occlusion" else tabular_mean_baseline)(*args)
        c.check(f"F5 {fn} con IGTD sin igtd_value_range lanza ValueError", False, "no lanzó")
    except ValueError:
        c.check(f"F5 {fn} con IGTD sin igtd_value_range lanza ValueError", True, "")
fixed = ImageRenderer.from_tintolib(igtd, igtd_value_range=(0.0, 1.0))
c.check("F5 IGTD con rango (0, 1) == TINTOlib sobre todo TRAIN",
        np.array_equal(fixed.render(data[features]), TintolibDiskRenderer(igtd).render(data[features])), "")
try:
    ImageRenderer(free.mapping, None, "matrix").render_scaled(np.full((1, len(features)), 0.5))
    c.check("F5 IGTD con min == max lanza ValueError", False, "no lanzó")
except ValueError:
    c.check("F5 IGTD con min == max lanza ValueError", True, "")

# F6: oclusión tabular con columnas enteras y referencia fraccionaria (sin FutureWarning).
import warnings

ints = data[features].iloc[:3].round().astype("int64")
weights = np.zeros(fixed.mapping.image_shape)
lin = nn.Sequential(nn.Flatten(), nn.Linear(int(np.prod(fixed.mapping.image_shape)), 1))
adapter_lin = TorchModelAdapter(lin)
with warnings.catch_warnings():
    warnings.simplefilter("error", FutureWarning)
    try:
        tocc = tabular_occlusion(adapter_lin, fixed, ints.iloc[[0]], data[features].mean(),
                                 resolve_target(adapter_lin.predict(fixed.render(ints.iloc[[0]]))[0], "regression"))
        c.check("F6 oclusión tabular con columnas int64 sin FutureWarning", np.isfinite(tocc).all(), "")
    except FutureWarning as exc:
        c.check("F6 oclusión tabular con columnas int64 sin FutureWarning", False, str(exc)[:80])

# F7: un mapa de CSV no se puede renderizar.
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "features_positions.csv")
    pd.DataFrame({"feature": ["a"], "row": [0], "column": [0]}).to_csv(path, index=False)
    csv_map = FeatureMapping.from_positions_csv(path, (2, 2), method="tinto")
    try:
        ImageRenderer(csv_map, output="matrix")
        c.check("F7 ImageRenderer rechaza mapas de CSV", False, "no lanzó")
    except ValueError:
        c.check("F7 ImageRenderer rechaza mapas de CSV", True, "")
    # F10: rutas fuera de la carpeta.
    pd.DataFrame({"images": ["../fuera.npy"], "values": [0]}).to_csv(os.path.join(tmp, "classification.csv"),
                                                                     index=False)
    try:
        load_tintolib_images(tmp, problem="classification")
        c.check("F10 load_tintolib_images rechaza rutas fuera de la carpeta", False, "no lanzó")
    except ValueError:
        c.check("F10 load_tintolib_images rechaza rutas fuera de la carpeta", True, "")

# F8: comparar mapas no lanza.
c.check("F8 FeatureMapping == no lanza (identidad)", (m == m) and not (m == FeatureMapping(["a"], [0], [0], (1, 1))), "")
c.finish()
