"""Comprobaciones del mapa píxel ↔ variable usando TINTOlib 1.4.0 como oráculo (CMC, solo TRAIN).

Ejecución: python codigo/xai/tests/check_mapping.py
"""

import math

import numpy as np
import pandas as pd
from _common import Checker, fit_tintolib_models, load_cmc_train

from xai import (FeatureMapping, ImageRenderer, TintolibDiskRenderer, aggregate_to_features,
                 map_heatmap_to_features_joel, tinto_blur_filter, unassigned_mass)

c = Checker("check_mapping")
data, target, original = load_cmc_train()
features = [col for col in data.columns if col != target]
c.info(f"CMC TRAIN: {data.shape[0]} filas, {len(features)} columnas tras one-hot: {features}")
rows = data.iloc[:40]

for fmt in ("npy", "png"):
    models = fit_tintolib_models(data, fmt=fmt, native=True)  # incluye zoom=1, como en los notebooks
    for name, model in models.items():
        mapping = FeatureMapping.from_tintolib(model)
        tag = f"{name}/{fmt}"
        if fmt == "npy":
            c.info(f"{name}: método {mapping.method}, rejilla {mapping.grid_shape}, zoom {mapping.zoom}, imagen "
                   f"{mapping.image_shape}, colisiones {mapping.collisions()}")
            # 1. El filtro replicado es el de TINTO.
            if mapping.blur_filter is not None:
                ref = model._TINTO__createFilter()
                c.check(f"{tag} filtro blur == TINTO.__createFilter", np.array_equal(ref, mapping.blur_filter),
                        f"forma {ref.shape}")
            # 2. Ida y vuelta: cada píxel del bloque central vuelve a su celda y contiene la variable.
            ok = True
            for f in mapping.features:
                rs, cs = mapping.core_slice(f)
                for r in range(rs.start, rs.stop):
                    for col in range(cs.start, cs.stop):
                        ok &= mapping.pixel_to_cell(r, col) == mapping.cell_of(f)
                        ok &= f in mapping.features_at(r, col)
            c.check(f"{tag} ida y vuelta píxel↔celda↔variable", ok, f"{mapping.n_features} variables")
            frame = mapping.to_frame()
            ref_frame = model._features_mapping
            c.check(f"{tag} to_frame == features_positions de TINTOlib",
                    frame["feature"].tolist() == ref_frame["feature"].tolist()
                    and np.array_equal(frame["row"], ref_frame["row"].astype(int))
                    and np.array_equal(frame["column"], ref_frame["column"].astype(int)), "")
            # 3. La partición reparte cada píxel cubierto con suma 1 y la agregación conserva la masa.
            for unit in ("core", "footprint"):
                part = mapping.partition(unit)
                total = part.sum(axis=0)
                covered = mapping.unit_weights(unit).sum(axis=0) > 0
                c.check(f"{tag} partición {unit} suma 1 en píxeles cubiertos",
                        np.allclose(total[covered], 1) and np.all(total[~covered] == 0), "")
                attr = np.random.default_rng(0).normal(size=mapping.image_shape)
                agg = aggregate_to_features(attr, mapping, unit=unit)
                c.check(f"{tag} conservación de masa {unit}",
                        math.isclose(agg.sum() + unassigned_mass(attr, mapping, unit), attr.sum(), abs_tol=1e-9), "")
        # 4. Renderizado en memoria == ficheros de TINTOlib, píxel a píxel.
        renderer = ImageRenderer.from_tintolib(model, channels="rgba")
        disk = TintolibDiskRenderer(model, channels="rgba").render(rows[features])
        mem = renderer.render(rows[features])
        if fmt == "npy":
            disk = disk[:, :1]
        c.check(f"{tag} ImageRenderer == TINTOlib transform", mem.shape == disk.shape and np.array_equal(mem, disk),
                f"forma {mem.shape}, dtype {mem.dtype}, max |dif| "
                f"{np.abs(mem - disk).max() if mem.shape == disk.shape else 'formas distintas'}")
        if fmt != "npy":
            continue
        # 5. Oráculo de perturbación: cambiamos una variable en la tabla y miramos qué píxeles cambia TINTOlib.
        disk_renderer = TintolibDiskRenderer(model)
        base_imgs = disk_renderer.render(rows[features])[:, 0]
        footprints = mapping.unit_weights("footprint") > 0
        cores = mapping.core_masks()
        ok_rule, ok_others, n_changed = True, True, 0
        # Canario: el mismo mapa con filas y columnas intercambiadas debe fallar el oráculo.
        swapped = FeatureMapping(mapping.features, mapping.cols, mapping.rows, mapping.grid_shape[::-1], mapping.zoom)
        swapped_cores = swapped.core_masks()
        swapped_mismatch = False
        for j, f in enumerate(features):
            changed = rows[features].astype(float)
            # Llevamos la fila 0 a un valor interior del rango de TRAIN (no altera el rango del lote).
            lo, hi = data[f].min(), data[f].max()
            new_value = lo + 0.37 * (hi - lo)
            changed.iloc[0, j] = new_value if changed.iloc[0, j] != new_value else lo
            diff = np.abs(disk_renderer.render(changed)[:, 0] - base_imgs) > 0
            ok_others &= not diff[1:].any()
            n_changed += int(diff[0].any())
            if mapping.method in ("refined", "igtd"):
                ok_rule &= np.array_equal(diff[0], cores[j])
                swapped_mismatch |= not np.array_equal(diff[0], swapped_cores[j])
            elif mapping.blur_filter is None:
                ok_rule &= not diff[0][~cores[j]].any()
            else:
                ok_rule &= not diff[0][~footprints[j]].any()
        rule = {"refined": "== bloque central", "igtd": "== bloque central",
                "tinto": "dentro del bloque central" if mapping.blur_filter is None else "dentro de la huella del blur"}
        c.check(f"{tag} oráculo: al cambiar una variable los píxeles que cambian están {rule[mapping.method]}",
                ok_rule, f"{n_changed}/{len(features)} variables cambian algún píxel")
        c.check(f"{tag} oráculo: cambiar la fila 0 no altera las demás imágenes del lote", ok_others, "")
        if mapping.method in ("refined", "igtd"):
            c.check(f"{tag} canario: el mapa traspuesto falla el oráculo", swapped_mismatch, "")
        # 6. Reparto exacto por muestra de TINTO: reconstruimos la matriz con responsibility().
        if mapping.method == "tinto" and mapping.blur_filter is not None and mapping.blur_option == "maximum":
            xs = renderer.scale(rows[features])
            mats = renderer.matrices(xs)
            ok = True
            for i in range(5):
                resp = mapping.responsibility(xs[i])
                contrib = mapping.footprint_weights() * xs[i][:, None, None]
                ok &= np.allclose((resp * contrib).sum(axis=0), mats[i])
            c.check(f"{tag} responsibility reconstruye la imagen (blur maximum)", ok, "5 filas")

# 7. Mapa de Joel: con TINTO pixels=8, zoom=4 y parche 16 la rejilla de parches es 2x2 y casi todo se recorta.
models = fit_tintolib_models(data, fmt="npy")
joel_map = FeatureMapping.from_tintolib(models["tinto_joel"])
patch_grid = joel_map.image_shape[0] // 16
heat = np.arange(patch_grid * patch_grid, dtype=float).reshape(patch_grid, patch_grid)
joel = map_heatmap_to_features_joel(joel_map.to_frame(), heat)
clipped = int(((joel_map.rows >= patch_grid) | (joel_map.cols >= patch_grid)).sum())
c.info(f"Joel TINTO (pixels=8, zoom=4, parche 16): rejilla de parches {patch_grid}x{patch_grid}; "
       f"{clipped}/{joel_map.n_features} variables caen fuera y se recortan al último parche; valores {joel}")
c.info(f"Joel TINTO: {len(joel_map.collisions())} celdas con varias variables: {joel_map.collisions()}")
try:
    FeatureMapping(["a"], [3], [0], (2, 2))
    c.check("ValueError con celda fuera de rejilla", False, "no lanzó")
except ValueError:
    c.check("ValueError con celda fuera de rejilla", True, "")
c.check("tinto_blur_filter centro = 1 y simétrico",
        tinto_blur_filter(2, 4, np.pi)[8, 8] == 1 and np.array_equal(tinto_blur_filter(2, 4, np.pi),
                                                                    tinto_blur_filter(2, 4, np.pi).T), "")
c.finish()
