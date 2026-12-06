# `xai`: explicaciones de CNN sobre imágenes de TINTOlib, llevadas a las variables tabulares

## Propósito

Convertimos datos tabulares en imágenes con TINTOlib 1.4.0 (TINTO, REFINED, IGTD), los clasificamos o
regresamos con una CNN y explicamos sus predicciones. El objetivo final es una **importancia por columna
de la tabla original**, no un mapa de píxeles. Esta librería hace ese paso de forma explícita y
comprobada: sabemos qué píxeles pinta cada variable, agregamos los mapas por variable y, cuando el
reparto por píxeles no basta (solapes de TINTO), perturbamos directamente la tabla y rehacemos la imagen.

Partimos del código de Joel (`XAI-in-Tabular-Image-ViTs/xai`), pero separamos lo que no depende del
modelo (mapa, agregación, máscaras, permutación) de lo que sí (gradientes y capas), y quitamos todo
lo específico del ViT (Attention Rollout, distancia media de atención, parches).

## Estructura

| Módulo | Qué hace | ¿Usa el modelo? |
| --- | --- | --- |
| `mapping.py` | `FeatureMapping`: variable ↔ celda ↔ píxeles, `zoom`, *blur* de TINTO, colisiones, particiones, `label_map` para Captum | No |
| `rendering.py` | `ImageRenderer`: tabla → imagen en memoria, idéntica a los ficheros de TINTOlib; `TintolibDiskRenderer`: referencia exacta que llama a TINTOlib; `load_tintolib_images` | No |
| `aggregation.py` | `aggregate_to_features` (suma, media, centro), `resize_map`, `unassigned_mass`, `group_scores` (one-hot → variable), `map_heatmap_to_features_joel` | No |
| `masks.py` | máscaras de RISE (rejilla y por variable), máscaras de oclusión, referencias (imagen media de TRAIN, constante, imagen de la fila media) | No |
| `targets.py` | `resolve_target` y `TargetSpec`: qué puntuación explicamos (binaria, multiclase, regresión) | No |
| `permutation.py` | `permutation_importance` por columna o grupo, a través del renderizador; métricas | Solo `predict` |
| `summary.py` | resumen global (media, |media|, sd, cv), normalización, acuerdo entre rankings (Spearman, Kendall, Jaccard top-k) | No |
| `plotting.py` | figuras: disposición de variables, superposición de atribuciones, barras de importancia | No |
| `adapters.py` | `TorchModelAdapter` (PyTorch) y `CallableModelAdapter` (cualquier `predict`) | Sí |
| `attribution.py` | IG, Expected Gradients, Grad-CAM / HiResCAM / Layer-CAM, RISE, oclusión por variable, oclusión tabular, curvas de borrado e inserción | Sí, vía adaptador |

Convenios: imágenes `(n, canales, alto, ancho)` `float32` (PyTorch); coordenadas `(fila, columna)` con
origen arriba a la izquierda, las mismas que escribe TINTOlib.

## Del píxel a la variable

TINTOlib guarda, para cada variable, su celda en una **rejilla base** (`features_positions.csv`,
`mappingMethod.py:52-71`). Al guardar la imagen repite cada celda en un bloque `zoom x zoom`
(`mappingMethod.py:95`) y la codifica con `plt.imsave` (`mappingMethod.py:101`). Lo comprobamos
leyendo el código y, sobre todo, usando TINTOlib como oráculo: cambiamos una variable en la tabla y
miramos qué píxeles cambian en el fichero que escribe (`tests/check_mapping.py`).

| Método | Rejilla base | Celda de la variable | Píxeles que pinta | Valor del píxel |
| --- | --- | --- | --- | --- |
| IGTD | `scale` (p. ej. `ceil(sqrt(F))²`) | `argsort(index[min_id])`, en orden por filas (`igtd.py:672-673`) | su bloque `zoom x zoom`; las celdas sobrantes quedan vacías (255) | `255 - 255·(x - min)/(max - min)`, con min y max de **todo el lote** transformado (`igtd.py:632-635`): negro = valor alto |
| REFINED | `ceil(sqrt(F))²` | `coords_MDS[j]` (`refined.py:181`, `Toolbox.py:193-205`) | su bloque `zoom x zoom`, una variable por celda | el valor escalado; 0 en celdas vacías |
| TINTO | `pixels x pixels` | PCA o t-SNE redondeado a la rejilla (`tinto.py:193`, `477`) | sin *blur*: su bloque; con *blur*: un filtro circular de radio `distance·steps` centrado en la celda (`tinto.py:203-284`) | sin *blur*: el valor (si dos variables comparten celda **gana la última**, `tinto.py:355`); con *blur*: `max` o media de `valor · filtro` de todas las variables |

Consecuencias que tratamos explícitamente:

- **Solapes de TINTO.** Varias variables pueden caer en la misma celda (`FeatureMapping.collisions()`).
  Con la configuración de Joel (`pixels=8`) pasa en los cuatro *notebooks* de TINTO suyos que revisamos (Sick, Boston, CMC, Credit) y en nuestro ajuste de CMC. Ningún método de píxeles puede
  separarlas: reciben la misma puntuación. Sin *blur*, la que se escribe antes no aparece en la imagen.
  Con *blur* `maximum`, una variable puede quedar tapada por el *blur* de sus vecinas: en CMC, 3 de 12
  variables no cambian ningún píxel de la fila probada. Para estas variables usamos los métodos tabulares
  (`tabular_occlusion`, `permutation_importance`).
- **Unidad de agregación.** `unit="core"` usa solo el bloque central; `unit="footprint"` incluye el *blur*
  y reparte cada píxel entre las variables en proporción al peso del filtro (`partition`).
  `responsibility(x)` da el reparto exacto de una muestra concreta (quién gana el `max` en cada píxel).
- **Reducción.** Para métodos aditivos (IG, EG) sumamos con una partición de suma 1, así que la suma
  sobre variables más `unassigned_mass` (fondo) es la suma del mapa. Para mapas no aditivos (CAM, RISE)
  promediamos sobre la huella. `reduction="center"` reproduce el criterio de Joel.
- **PNG.** `plt.imsave` normaliza cada imagen con su propio mínimo y máximo antes del `cmap`. Por tanto
  el valor de un píxel depende también de las demás variables de la fila. `ImageRenderer` lo replica y
  da el mismo PNG byte a byte; con `format="npy"` la imagen es la matriz sin esa normalización.
- **Canales.** `channels="gray"` toma el canal R y solo es válido con `cmap` grises (`binary` de TINTO,
  `gray` de IGTD); con `viridis` (por defecto en REFINED) el canal R no es monótono y el renderizador
  lanza un error: usamos `channels="rgb"`.
- **IGTD y el lote.** Con el `MinMaxScaler` ajustado en TRAIN, `igtd_value_range=(0, 1)` da las mismas
  imágenes que TINTOlib sobre TRAIN y no depende del lote; `tabular_occlusion` y `tabular_mean_baseline`
  lo exigen con IGTD, porque renderizan lotes de pocas filas.
- **Mapa de Joel.** `map_heatmap_to_features` indexa el mapa por parches con la celda de la rejilla base.
  Es correcto cuando cada parche es una celda (IGTD con parche 1; REFINED y TINTO con `zoom` igual al
  parche, 16). Sus *notebooks* de TINTO muestran `zoom=4` en el código (imagen de 32 px, rejilla de parches 2x2,
  casi todas las variables recortadas al último parche) pero imágenes de 128 px en la salida guardada
  (que encaja con `zoom=16`, caso correcto); no sabemos cuál se ejecutó.

## Métodos

Todos explican una imagen y una `TargetSpec` fija, resuelta una vez con `resolve_target` sobre la imagen
original (como `resolve_target_score` de Joel, pero aplicable a lotes y derivable en PyTorch).

- **Integrated Gradients** (`integrated_gradients`): regla del trapecio (Joel) o Gauss-Legendre (Captum).
  La referencia por defecto es la imagen media de TRAIN (`mean_baseline`); devolvemos el hueco de
  completitud. Con ReLU recomendamos 128-256 pasos.
- **Expected Gradients** (`expected_gradients`): IG promediado sobre referencias de TRAIN; mide la
  sensibilidad a la referencia. Devuelve el hueco de cada muestra para contrastarlo con su error estándar.
- **Grad-CAM, HiResCAM, Layer-CAM** (`grad_cam`): sobre cualquier capa convolucional por nombre.
  `relu=False` conserva la evidencia negativa (regresión). Grad-CAM promedia el gradiente por canal y
  puede marcar zonas que el modelo no usa; HiResCAM y Layer-CAM no.
- **RISE** (`rise` con `rise_grid_masks` o `rise_feature_masks`): las máscaras por variable conservan u
  ocultan cada grupo de celda entero; `rise_feature_importance` da el estimador de Petsiuk y
  `kept_minus_dropped`.
- **Oclusión** (`feature_occlusion`): oculta los píxeles de cada variable. **Oclusión tabular**
  (`tabular_occlusion`): pone la variable en su valor de referencia en la tabla y TINTOlib repinta.
- **Permutation importance** (`permutation_importance` + `make_image_score_fn`): global, por variable
  original (grupos one-hot con `one_hot_groups`), con accuracy, log-loss, RMSE o MAE.
- **Evaluación** (`deletion_insertion_curves`): borrado e inserción por variable siguiendo un ranking.

## Uso

```python
from xai import (FeatureMapping, ImageRenderer, TorchModelAdapter, aggregate_to_features, grad_cam,
                 integrated_gradients, mean_baseline, one_hot_groups, permutation_importance,
                 make_image_score_fn, resolve_target)

renderer = ImageRenderer.from_tintolib(image_model, channels="gray")   # image_model ajustado en TRAIN
mapping = renderer.mapping
train_images = renderer.render(X_train)            # o load_tintolib_images(carpeta)
adapter = TorchModelAdapter(cnn)                   # cnn: torch.nn.Module (n, c, h, w) -> (n, salidas)

x = train_images[:1]
spec = resolve_target(adapter.predict(x)[0], task="multiclass")          # clase predicha, fija
ig = integrated_gradients(adapter, x, mean_baseline(train_images), spec, n_steps=128)
ig_by_feature = aggregate_to_features(ig.attributions, mapping, unit="footprint")
cam = grad_cam(adapter, x, "stage3", spec, variant="layercam")
cam_by_feature = aggregate_to_features(cam.heatmap, mapping, unit="footprint", reduction="mean")
pi = permutation_importance(make_image_score_fn(renderer, adapter, "multiclass", "accuracy"),
                            X_val, y_val, groups=one_hot_groups(X_val.columns, original_columns))
```

Para regresión, los métodos de perturbación usan `spec.as_change(prediccion)` (−|Δ| respecto a la
predicción original), como Joel.

## Comprobaciones

Scripts en `tests/` (no usamos pytest). `python codigo/xai/tests/run_all.py` ejecuta los cinco y sale con
código 1 si alguno falla. Usan solo la partición de TRAIN de CMC y Boston y CNN con pesos aleatorios.

- `check_mapping.py`: el filtro de *blur* es el de TINTO; ida y vuelta píxel ↔ celda ↔ variable;
  particiones con suma 1 y conservación de masa; `ImageRenderer` es idéntico a los ficheros `.npy` y `.png`
  de TINTOlib en 5 configuraciones; oráculo de perturbación (los píxeles que cambian al cambiar una
  variable están en su huella); canario: un mapa traspuesto falla el oráculo; `responsibility`
  reconstruye la imagen con *blur* `maximum`.
- `check_methods.py`: completitud de IG (y un canario, gradiente·(x−b), que la incumple), completitud de
  EG en esperanza (y su canario); IG, Grad-CAM y oclusión iguales a Captum (`IntegratedGradients`,
  `LayerGradCam`, `FeatureAblation` con `feature_mask=label_map`); un modelo sintético que solo lee
  dos variables: IG, oclusión, RISE, HiResCAM, Layer-CAM, oclusión tabular y permutation importance
  las ponen arriba y dan 0 al resto; el borrado con el ranking de IG cae antes que uno aleatorio.
- `check_real_dataset.py`: recorrido completo con PNG (gris en TINTO e IGTD, RGB en REFINED) para CMC (multiclase) y Boston (regresión)
  con TINTO, IGTD y REFINED: formas, tipos, finitud, colisiones, agrupación one-hot, figuras y tablas.
- `check_doctests.py`: ejemplos de los docstrings.
- `check_review_regressions.py`: una comprobación por cada hallazgo de la revisión adversarial
  (reparto sin pérdida en `responsibility`, gris solo con `cmap` gris, Grad-CAM con pesos congelados o
  bajo `torch.no_grad()`, TINTOlib no supervisado, rango fijo de IGTD, columnas enteras, mapas de CSV,
  comparación de mapas, carpeta restaurada y rutas fuera de la carpeta).

## Limitaciones

- Solo TINTO con `submatrix=True` (valor por defecto), IGTD y REFINED. DeepInsight, Fotomics y las
  demás transformaciones de TINTOlib no están cubiertas (el mapa `generic` lee su CSV, pero no renderiza).
- REFINED necesita `mpirun` para su *hill climbing*; las comprobaciones lo ajustan sin él (mismo MDS y
  asignación inicial). El código de imagen y el mapa que probamos son los de TINTOlib.
- La réplica de TINTOlib está atada a la versión 1.4.0; si cambia, `TintolibDiskRenderer` sigue siendo
  exacto y `check_mapping.py` detecta la diferencia.
- Los modelos de las comprobaciones no están entrenados: validamos la mecánica, no la calidad de las
  explicaciones. Las pruebas de aleatorización de modelo o datos (Adebayo et al.) necesitan un modelo
  entrenado y quedan para cuando exista.
- IGTD normaliza la intensidad con el lote transformado; para explicar filas sueltas conviene fijar
  `igtd_value_range`.
