"""Recorrido completo sobre datos reales (solo TRAIN): CMC (multiclase) y Boston (regresión), con las
imágenes PNG que produciría TINTOlib y una CNN con pesos aleatorios (sin entrenar).

No valida la calidad de las explicaciones (el modelo no está entrenado), sino formas, tipos, finitud,
el paso píxel → variable con cada método de TINTOlib y que todos los métodos encajan entre sí.
Guarda figuras y tablas en `XAI_CHECK_OUTPUT` (o `tests/output`).

Ejecución: python codigo/xai/tests/check_real_dataset.py
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from _common import Checker, fit_tintolib_models, load_boston_train, load_cmc_train, make_cnn, output_dir

from xai import (ImageRenderer, TorchModelAdapter, aggregate_to_features, expected_gradients, feature_occlusion,
                 grad_cam, group_scores, integrated_gradients, make_image_score_fn, mean_baseline, one_hot_groups,
                 permutation_importance, rank_agreement, resolve_target, rise, rise_feature_importance,
                 rise_feature_masks, summarize_importance, tabular_occlusion)
from xai.rendering import is_gray_cmap
from xai.plotting import plot_attribution_overlay, plot_feature_importance, plot_feature_layout

torch.set_num_threads(2)
c = Checker("check_real_dataset")
out = output_dir()
N_EXPLAIN = 12


def explain_dataset(dataset, data, target, original, task, n_out):
    features = [col for col in data.columns if col != target]
    X, y = data[features], data[target].to_numpy()
    groups = one_hot_groups(features, original)
    models = fit_tintolib_models(data, fmt="png")
    for name in ("tinto_joel", "igtd", "refined"):
        tag = f"{dataset}/{name}"
        # Gris para los cmap grises (TINTO, IGTD); RGB para viridis (REFINED). IGTD con rango fijo (0, 1).
        channels = "gray" if is_gray_cmap(models[name].cmap) else "rgb"
        renderer = ImageRenderer.from_tintolib(models[name], channels=channels,
                                               igtd_value_range=(0.0, 1.0) if name == "igtd" else None)
        mapping = renderer.mapping
        images = renderer.render(X)
        n_channels = 1 if channels == "gray" else 3
        c.check(f"{tag} imágenes PNG ({channels})", images.shape == (len(X), n_channels) + mapping.image_shape
                and images.dtype == np.float32 and 0 <= images.min() and images.max() <= 1,
                f"forma {images.shape}, dtype {images.dtype}, rango [{images.min():.2f}, {images.max():.2f}]")
        cnn = make_cnn(n_channels, mapping.image_shape, n_out)
        adapter = TorchModelAdapter(cnn)
        baseline = mean_baseline(images)
        per_method = {m: [] for m in ("ig", "eg", "gradcam", "hirescam", "layercam", "rise", "occlusion",
                                      "tabular_occlusion")}
        for i in range(N_EXPLAIN):
            x = images[i:i + 1]
            spec = resolve_target(adapter.predict(x)[0], task)
            change = spec.as_change(float(spec.score(adapter.predict(x))[0])) if task == "regression" else spec
            ig = integrated_gradients(adapter, x, baseline, spec, n_steps=128)
            per_method["ig"].append(aggregate_to_features(ig.attributions, mapping, unit="footprint"))
            eg = expected_gradients(adapter, x, images, spec, n_samples=64, rng=i)
            per_method["eg"].append(aggregate_to_features(eg.attributions, mapping, unit="footprint"))
            for variant in ("gradcam", "hirescam", "layercam"):
                cam = grad_cam(adapter, x, "block", spec, variant=variant, relu=task != "regression")
                per_method[variant].append(aggregate_to_features(cam.heatmap, mapping, unit="footprint",
                                                                 reduction="mean"))
            masks, keep, grp = rise_feature_masks(300, mapping, p_keep=0.5, rng=i)
            rres = rise(adapter, x, masks, baseline, change, p_keep=0.5)
            per_method["rise"].append(rise_feature_importance(rres.scores, keep, grp, 0.5, mapping.features)["kept_minus_dropped"])
            per_method["occlusion"].append(feature_occlusion(adapter, x, mapping, baseline, change))
            per_method["tabular_occlusion"].append(tabular_occlusion(adapter, renderer, X.iloc[[i]], X.median(), change))
            if i == 0:
                fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
                plot_feature_layout(mapping, ax=axes[0])
                plot_attribution_overlay(x[0], ig.attributions.sum(axis=0), mapping, ax=axes[1],
                                         title=f"IG (referencia: imagen media de TRAIN), {spec.name}")
                plot_feature_importance(per_method["ig"][0], ax=axes[2], title="IG agregado por variable (huella)")
                fig.suptitle(f"{dataset.upper()} / {name}: CNN sin entrenar, solo para ver el recorrido")
                fig.tight_layout()
                fig.savefig(out / f"{dataset}_{name}_ig.png", dpi=110)
                plt.close(fig)
        summaries = {}
        for method, rows in per_method.items():
            frame = pd.DataFrame(rows)
            ok = list(frame.columns) == mapping.features and np.isfinite(frame.to_numpy()).all()
            summaries[method] = summarize_importance(frame)
            # Las variables que comparten celda reciben lo mismo en los métodos de píxel.
            same = all(np.allclose(frame[a], frame[b]) for cells in mapping.collisions().values()
                       for a, b in zip(cells, cells[1:]))
            pixel_method = method not in ("tabular_occlusion",)
            c.check(f"{tag} {method}: tabla {frame.shape} finita con todas las variables"
                    + (" y colisiones iguales" if pixel_method and mapping.collisions() else ""),
                    ok and (same or not pixel_method), "")
        table = pd.DataFrame({m: s["mean_abs"] for m, s in summaries.items()})
        table.to_csv(out / f"{dataset}_{name}_mean_abs_importance.csv")
        agreement = pd.DataFrame({m: rank_agreement(table["ig"], table[m], k=3) for m in table.columns}).T
        agreement.to_csv(out / f"{dataset}_{name}_agreement_vs_ig.csv")
        c.info(f"{tag} acuerdo con IG (Spearman): {agreement['spearman'].round(2).to_dict()}")
        grouped = group_scores(table["ig"], groups)
        c.check(f"{tag} agrupación one-hot → variables originales", set(grouped.index) == set(original),
                f"{len(table)} columnas → {len(grouped)} variables")
        metric = "neg_rmse" if task == "regression" else "accuracy"
        pi = permutation_importance(make_image_score_fn(renderer, adapter, task, metric), X.iloc[:300], y[:300],
                                    groups=groups, n_repeats=2, rng=0)
        pi.to_csv(out / f"{dataset}_{name}_permutation_importance.csv")
        c.check(f"{tag} permutation importance por variable original", set(pi.index) == set(original)
                and np.isfinite(pi["importance_mean"]).all(), f"{metric} sin permutar {pi.attrs['baseline_score']:.3f}")


cmc, cmc_target, cmc_original = load_cmc_train()
explain_dataset("cmc", cmc, cmc_target, cmc_original, "multiclass", 3)
boston, boston_target, boston_original = load_boston_train()
explain_dataset("boston", boston, boston_target, boston_original, "regression", 1)

# IGTD depende del lote: renderizamos una fila de Boston sola y dentro de TRAIN (salida npy, sin PNG).
models = fit_tintolib_models(boston, fmt="npy")
igtd = ImageRenderer.from_tintolib(models["igtd"])
features = [col for col in boston.columns if col != boston_target]
xs = igtd.scale(boston[features])
row = int(np.argmin(xs.max(axis=1)))
alone, in_batch = igtd.render(boston[features].iloc[[row]]), igtd.render(boston[features])[row:row + 1]
diff = float(np.abs(alone - in_batch).max())
c.info(f"boston/igtd: fila {row} con valores escalados en [{xs[row].min():.2f}, {xs[row].max():.2f}]; sola vs en el lote "
       f"de TRAIN max |dif| = {diff:.1f} (escala 0-255)")
c.check("boston/igtd: la imagen de una fila depende del lote con el que se transforma (igtd.py:632-635)", diff > 0,
        "usamos ImageRenderer(igtd_value_range=...) para fijar el rango")
c.finish()
