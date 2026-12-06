"""Comprobaciones de los métodos con modelos PyTorch: CNN aleatoria (sin entrenar) y modelos sintéticos
cuya salida depende solo de píxeles conocidos. Contrastamos con Captum donde existe el mismo método.

Ejecución: python codigo/xai/tests/check_methods.py
"""

import numpy as np
import pandas as pd
import torch
from _common import Checker, fit_tintolib_models, load_cmc_train, make_cnn
from torch import nn

from xai import (FeatureMapping, ImageRenderer, TorchModelAdapter, aggregate_to_features, deletion_insertion_curves,
                 expected_gradients, feature_occlusion, grad_cam, integrated_gradients, make_image_score_fn,
                 mean_baseline, permutation_importance, resolve_target, rise, rise_feature_importance,
                 rise_feature_masks, rise_grid_masks, tabular_occlusion, top_k, unassigned_mass)

torch.set_num_threads(2)
c = Checker("check_methods")
data, target, original = load_cmc_train()
features = [col for col in data.columns if col != target]
models = fit_tintolib_models(data, fmt="npy")
X = data[features]


class ScoreModule(nn.Module):
    """Envolvemos el modelo para que Captum explique la misma puntuación escalar que nosotros."""

    def __init__(self, model, spec):
        super().__init__()
        self.model, self.spec = model, spec

    def forward(self, x):
        return self.spec.score(self.model(x))


class SyntheticLinear(nn.Module):
    """Salida = suma de w * x con w distinto de 0 solo en los bloques de las variables elegidas.

    La capa `conv` es la identidad (1x1, peso 1) para poder aplicar la familia CAM.
    """

    def __init__(self, weight_map):
        super().__init__()
        h, w = weight_map.shape
        self.conv = nn.Conv2d(1, 1, 1, bias=False)
        self.conv.weight.data.fill_(1.0)
        self.flatten = nn.Flatten()
        self.head = nn.Linear(h * w, 1, bias=False)
        self.head.weight.data = torch.tensor(weight_map.reshape(1, -1), dtype=torch.float32)

    def forward(self, x):
        return self.head(self.flatten(self.conv(x)))


# ---------------------------------------------------------------- 1. CNN aleatoria: completitud y Captum
for name in ("igtd", "refined", "tinto_joel"):
    renderer = ImageRenderer.from_tintolib(models[name])
    mapping = renderer.mapping
    images = renderer.render(X)
    baseline = mean_baseline(images)
    x = images[3:4]
    for task, n_out in (("binary", 1), ("multiclass", 3), ("regression", 1)):
        cnn = make_cnn(1, mapping.image_shape, n_out)
        adapter = TorchModelAdapter(cnn)
        spec = resolve_target(adapter.predict(x)[0], task)
        tag = f"{name}/{task}"
        # Escala de la puntuación: si f(x) - f(b) es casi 0, el error relativo solo mide ruido.
        scale = max(abs(float(spec.score(adapter.predict(x))[0] - spec.score(adapter.predict(baseline))[0])),
                    float(np.std(spec.score(adapter.predict(images[:300])))))
        for method, steps in (("gausslegendre", 64), ("gausslegendre", 256), ("trapezoid", 256)):
            ig = integrated_gradients(adapter, x, baseline, spec, n_steps=steps, method=method)
            detail = (f"suma={ig.attributions.sum():.6f} f(x)-f(b)={ig.score_input - ig.score_baseline:.6f} "
                      f"error relativo={ig.relative_gap:.2e}")
            if steps == 64:
                # Con ReLU (no derivable) 64 nodos de Gauss-Legendre no bastan; solo lo registramos.
                c.info(f"{tag} IG completitud ({method}, {steps} pasos): {detail}")
            else:
                c.check(f"{tag} IG completitud ({method}, {steps} pasos): |hueco| < 1% de max(|f(x)-f(b)|, sd f)",
                        abs(ig.completeness_gap) < 1e-2 * scale, f"{detail} sd/escala={scale:.2e}")
        # Canario: gradiente x (x - b) sin integrar debe incumplir la completitud mucho más.
        _, g = adapter.input_gradients(x, spec)
        gxi_gap = abs(((x - baseline) * g).sum() - (ig.score_input - ig.score_baseline))
        gxi_rel = gxi_gap / (abs(ig.score_input - ig.score_baseline) + 1e-12)
        c.check(f"{tag} canario: gradiente·(x-b) incumple la completitud", gxi_rel > 10 * ig.relative_gap,
                f"error relativo canario={gxi_rel:.2e} vs IG={ig.relative_gap:.2e}")
        # Contraste con Captum (mismo número de pasos y regla de Gauss-Legendre).
        from captum.attr import FeatureAblation, IntegratedGradients, LayerGradCam

        wrapped = ScoreModule(cnn, spec)
        cap = IntegratedGradients(wrapped).attribute(torch.tensor(x), baselines=torch.tensor(baseline),
                                                     n_steps=64, method="gausslegendre").detach().numpy()[0]
        ours = integrated_gradients(adapter, x, baseline, spec, n_steps=64, method="gausslegendre").attributions
        c.check(f"{tag} IG == Captum IntegratedGradients", np.allclose(ours, cap, rtol=1e-3, atol=1e-6),
                f"max |dif| {np.abs(ours - cap).max():.2e}")
        cam = grad_cam(adapter, x, "block", spec, variant="gradcam")
        cap_cam = LayerGradCam(wrapped, cnn.block).attribute(torch.tensor(x), relu_attributions=True)
        cap_cam = cap_cam.detach().numpy()[0, 0]
        c.check(f"{tag} Grad-CAM == Captum LayerGradCam", np.allclose(cam.layer_map, cap_cam, rtol=1e-4, atol=1e-7),
                f"mapa de capa {cam.layer_map.shape}, ampliado {cam.heatmap.shape}")
        labels, groups = mapping.label_map("core")
        mask = np.where(labels < 0, len(groups), labels)
        cap_abl = FeatureAblation(wrapped).attribute(torch.tensor(x), baselines=torch.tensor(baseline),
                                                     feature_mask=torch.tensor(mask[None, None]))
        cap_abl = cap_abl.detach().numpy()[0, 0]
        occ = feature_occlusion(adapter, x, mapping, baseline, spec)
        cap_by_feature = pd.Series({f: cap_abl[mapping.core_slice(f)].mean() for f in mapping.features})
        c.check(f"{tag} oclusión por variable == Captum FeatureAblation(feature_mask=label_map)",
                np.allclose(occ, cap_by_feature[occ.index], rtol=1e-4, atol=1e-6),
                f"max |dif| {np.abs(occ - cap_by_feature[occ.index]).max():.2e}")
        if task == "regression":
            eg = expected_gradients(adapter, x, images, spec, n_samples=4000, rng=0)
            se = eg.sample_gaps.std(ddof=1) / np.sqrt(len(eg.sample_gaps))
            c.check(f"{tag} Expected Gradients completitud en esperanza (|hueco| < 4 errores estándar)",
                    abs(eg.completeness_gap) < 4 * se,
                    f"suma={eg.attributions.sum():.5f} f(x)-media f(b)={eg.score_input - eg.score_baseline:.5f} "
                    f"hueco={eg.completeness_gap:.2e} error estándar={se:.2e}")
            # Canario: evaluar el gradiente siempre en x (sin muestrear el camino) rompe la completitud en esperanza.
            refs = images[np.random.default_rng(1).integers(0, len(images), 2000)]
            _, gx = adapter.input_gradients(x, spec)
            fb = spec.score(adapter.predict(refs))
            bad = ((x - refs) * gx).reshape(len(refs), -1).sum(axis=1) - (eg.score_input - fb)
            bad_se = bad.std(ddof=1) / np.sqrt(len(bad))
            c.check(f"{tag} canario EG: gradiente fijo en x da un hueco > 4 errores estándar",
                    abs(bad.mean()) > 4 * bad_se, f"hueco canario={bad.mean():.2e} error estándar={bad_se:.2e}")
            for variant in ("hirescam", "layercam"):
                res = grad_cam(adapter, x, "stem", spec, variant=variant)
                c.check(f"{tag} {variant} forma y no negatividad", res.heatmap.shape == mapping.image_shape
                        and res.heatmap.min() >= 0, f"capa {res.layer_map.shape}")

# ---------------------------------------------------------------- 2. Modelo sintético con variables conocidas
for name in ("igtd", "refined", "tinto_noblur"):
    renderer = ImageRenderer.from_tintolib(models[name], igtd_value_range=(0.0, 1.0) if name == "igtd" else None)
    mapping = renderer.mapping
    images = renderer.render(X)
    used = {"wife_age": 2.0, "num_children": 1.0}
    if any(f in sum(mapping.collisions().values(), []) for f in used):
        c.info(f"{name}: las variables usadas comparten celda; saltamos")
        continue
    weight_map = np.zeros(mapping.image_shape)
    for f, w in used.items():
        weight_map[mapping.core_slice(f)] = w
    model = SyntheticLinear(weight_map)
    adapter = TorchModelAdapter(model)
    xs = renderer.scale(X)
    idx = int(np.flatnonzero((xs[:, features.index("wife_age")] > 0.2) & (xs[:, features.index("num_children")] > 0.2))[0])
    x = images[idx:idx + 1]
    zero = np.zeros_like(x)
    spec = resolve_target(adapter.predict(x)[0], "regression")
    tag = f"{name}/sintético"
    expected = pd.Series({f: (weight_map * x[0, 0])[mapping.core_slice(f)].sum() for f in mapping.features})
    ig = integrated_gradients(adapter, x, zero, spec, n_steps=16)
    ig_f = aggregate_to_features(ig.attributions, mapping)
    unused = [f for f in mapping.features if f not in used]
    c.check(f"{tag} IG por variable == contribución exacta w·x", np.allclose(ig_f[expected.index], expected, atol=1e-4),
            f"top2 {top_k(ig_f, 2)}; IG={ig_f[list(used)].round(4).to_dict()}")
    c.check(f"{tag} IG: variables no usadas y fondo con atribución 0",
            np.abs(ig_f[unused]).max() < 1e-6 and abs(unassigned_mass(ig.attributions, mapping)) < 1e-6,
            f"max |IG no usadas|={np.abs(ig_f[unused]).max():.1e}")
    occ = feature_occlusion(adapter, x, mapping, zero, spec)
    c.check(f"{tag} oclusión: no usadas exactamente 0 y top2 correcto",
            np.abs(occ[unused]).max() == 0 and top_k(occ, 2) == list(used), f"{occ[list(used)].round(4).to_dict()}")
    for variant in ("hirescam", "layercam"):
        res = grad_cam(adapter, x, "conv", spec, variant=variant)
        cam_f = aggregate_to_features(res.heatmap, mapping, reduction="mean")
        c.check(f"{tag} {variant}: top2 son las variables usadas y el resto 0",
                top_k(cam_f, 2) == list(used) and cam_f[unused].abs().max() == 0, f"{cam_f[list(used)].round(4).to_dict()}")
    res = grad_cam(adapter, x, "conv", spec, variant="hirescam", relu=False)
    c.check(f"{tag} HiResCAM suma == f(x) con cabeza lineal", np.isclose(res.layer_map.sum(), res.score, rtol=1e-5), "")
    gc = grad_cam(adapter, x, "conv", spec, variant="gradcam")
    gc_f = aggregate_to_features(gc.heatmap, mapping, reduction="mean")
    c.info(f"{tag} Grad-CAM (pesos medios por canal) top3 {top_k(gc_f, 3)}: con un canal es proporcional a la "
           f"intensidad, no al uso; correlación con la imagen {np.corrcoef(gc.heatmap.ravel(), x.ravel())[0, 1]:.3f}")
    masks, keep, groups = rise_feature_masks(4000, mapping, p_keep=0.5, rng=1)
    rres = rise(adapter, x, masks, zero, spec, p_keep=0.5)
    rf = rise_feature_importance(rres.scores, keep, groups, 0.5)
    kmd = rf["kept_minus_dropped"]
    c.check(f"{tag} RISE por variable: top2 correcto y kept−dropped ≈ w·x",
            top_k(kmd, 2) == list(used) and np.allclose(kmd[list(used)], expected[list(used)], rtol=0.1),
            f"{kmd[list(used)].round(4).to_dict()} vs {expected[list(used)].round(4).to_dict()}; "
            f"max |no usadas| {kmd[unused].abs().max():.3f}")
    grid = rise_grid_masks(500, mapping.image_shape, grid_size=4, p_keep=0.5, rng=2)
    gres = rise(adapter, x, grid, zero, spec, p_keep=0.5)
    c.check(f"{tag} RISE rejilla: forma y finitud", gres.saliency.shape == mapping.image_shape
            and np.isfinite(gres.saliency).all(), "")
    ref_row = X.median()
    tocc = tabular_occlusion(adapter, renderer, X.iloc[[idx]], ref_row, spec)
    c.check(f"{tag} oclusión tabular: no usadas exactamente 0", np.abs(tocc[unused]).max() == 0,
            f"{tocc[list(used)].round(4).to_dict()}")
    curves = deletion_insertion_curves(adapter, x, mapping, top_k(ig_f, mapping.n_features), zero, spec)
    rnd = deletion_insertion_curves(adapter, x, mapping, list(np.random.default_rng(3).permutation(mapping.features)),
                                    zero, spec)
    c.check(f"{tag} borrado con ranking IG cae antes que uno aleatorio",
            curves.attrs["deletion_auc"] < rnd.attrs["deletion_auc"]
            and curves.attrs["insertion_auc"] > rnd.attrs["insertion_auc"],
            f"AUC borrado {curves.attrs['deletion_auc']:.3f} vs {rnd.attrs['deletion_auc']:.3f}; "
            f"inserción {curves.attrs['insertion_auc']:.3f} vs {rnd.attrs['insertion_auc']:.3f}")
    # Permutation importance a través de TINTOlib: y = predicción del propio modelo sin permutar.
    y = adapter.predict(images)[:, 0]
    score_fn = make_image_score_fn(renderer, adapter, "regression", "neg_rmse")
    pi = permutation_importance(score_fn, X, y, n_repeats=3, rng=0)
    c.check(f"{tag} permutation importance: usadas > 0, no usadas 0 salvo ruido float32 (<1e-5 relativo, salida npy)",
            set(pi.index[:2]) == set(used)
            and pi.loc[unused, "importance_mean"].abs().max() < 1e-5 * pi["importance_mean"].max(),
            f"{pi['importance_mean'].round(4).head(4).to_dict()}")

# ---------------------------------------------------------------- 3. PNG: la normalización por imagen acopla variables
png_models = fit_tintolib_models(data, fmt="png")
# TINTO sin blur (cmap binary, gris): el modelo solo lee los píxeles de wife_age.
renderer = ImageRenderer.from_tintolib(png_models["tinto_noblur"])
mapping = renderer.mapping
images = renderer.render(X)
weight_map = np.zeros(mapping.image_shape)
weight_map[mapping.core_slice("wife_age")] = 1.0
adapter = TorchModelAdapter(SyntheticLinear(weight_map))
y = adapter.predict(images)[:, 0]
pi = permutation_importance(make_image_score_fn(renderer, adapter, "regression", "neg_rmse"), X, y, n_repeats=3, rng=0)
others = pi.drop(index="wife_age")["importance_mean"]
c.info(f"tinto_noblur/png: el modelo solo lee los píxeles de wife_age, pero permutar otras variables también cambia la "
       f"salida: importancia wife_age={pi.loc['wife_age', 'importance_mean']:.4f}, otras max={others.max():.4f} "
       f"({(others > 0).sum()}/{len(others)} > 0). Causa: plt.imsave normaliza cada imagen con su min/max.")
c.check("tinto_noblur/png: wife_age sigue siendo la más importante", pi.index[0] == "wife_age", "")
igtd = ImageRenderer.from_tintolib(models["igtd"])
fixed = ImageRenderer(igtd.mapping, igtd.transformer, "matrix", igtd_value_range=(0.0, 1.0))
c.check("igtd con igtd_value_range fijo: la fila no depende del lote",
        np.array_equal(fixed.render(X.iloc[[0]]), fixed.render(X)[0:1]), "")
c.finish()
