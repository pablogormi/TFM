# Notas para la memoria

Lista de trabajo con los puntos que hay que tratar en la memoria escrita. No es texto de la memoria: cada
sección resume qué hacemos, en qué se diferencia de la referencia (el repositorio de Joel,
[XAI-in-Tabular-Image-ViTs](https://github.com/JoelR003/XAI-in-Tabular-Image-ViTs), o TINTOlib), por qué es
mejor, dónde está en el código y de qué ejecución sale cada número.

**Cómo añadir un punto.** Una sección `##` por punto con, en este orden: *Qué hacemos*, *Referencia*, *Por qué
es mejor*, *Dónde está* (`fichero:línea`, sección del notebook, commit) y *Evidencia* (dataset, partición,
semilla, transformación, arquitectura y máquina). Los números obtenidos en el Mac se marcan como **indicativos**
hasta repetirlos en el PC con Windows. Los enlaces a Joel apuntan a su commit
[`b48b7bc`](https://github.com/JoelR003/XAI-in-Tabular-Image-ViTs/tree/b48b7bc); las líneas de TINTOlib son de la
versión 1.4.0 (`TINTOlib==1.4.0` en `requirements.txt`, en la raíz del repo; la copia instalada está en el
`codigo/.venv` del checkout principal). Los notebooks se citan por sección y no
por celda, porque las celdas cambian de número.

## 1. Fidelidad por columna frente a la tabla de fidelidad de Joel

**Qué hacemos.** En los notebooks de TINTO (`codigo/notebooks/binary/{crx,sick}/CNN_TINTO.ipynb`, sección 8.4,
commit `2383c56`) medimos la fidelidad del **orden de columnas** que da cada método. Para cada fila, método y
vista ordenamos las columnas por su puntuación con signo, ponemos las `k` primeras en su media de TRAIN, **TINTO
vuelve a pintar la imagen** (`renderer.render`) y medimos la caída de la puntuación explicada (el logit de la
clase predicha, con signo −1 si es la clase 0). Resumimos con
la AOPC (caída media para `k = 1..10`) y damos la diferencia por fila entre vistas con su error estándar. Solo
usamos validación (submuestra fija de hasta 200 filas, semilla `SEED`). Como controles: un orden aleatorio, la
oclusión tabular como referencia (no es un techo) y dos órdenes sin modelo (área que pinta la columna en la fila y
`|x - media|` escalado).

- Ojo: el código de la sección 8.4 está en el propio notebook. La función de la librería
  [`deletion_insertion_curves`](../codigo/xai/attribution.py#L393) (`codigo/xai/attribution.py:393`) también
  borra por columnas, pero lo hace con máscaras de píxeles (pega la referencia en la celda o la huella de la
  columna) y no vuelve a pintar la imagen. Hoy solo la usa `codigo/xai/tests/check_methods.py`.
- La sección 8.4 solo tiene curva de **borrado**. Joel mide borrado e inserción.

**Referencia (Joel).**
[`PatchOcclusion.run_deletion_curve_ablation`](https://github.com/JoelR003/XAI-in-Tabular-Image-ViTs/blob/b48b7bc/xai/PatchOcclusion.py#L349)
ordena **parches de 16 px** de la imagen según el mapa del método y los sustituye por el parche de la imagen
media de TRAIN (`fill_mode="reference"`, `deletion_reference_image = np.mean(X_train_img, ...)`, celda 184). La
inserción (`run_insertion_curve`, mismo fichero) parte de la imagen media de TRAIN (`baseline_mode="mean"`,
`get_baseline_image`, `PatchOcclusion.py:498-512`) y va copiando los parches originales. Las dos recorren todos
los parches (`max_k=None`) de dos en dos (`step=2`) en las **50 primeras filas de TEST**, y el orden aleatorio se
fija con la semilla `64 + índice` (`PatchOcclusion.py:399`). En crx con TINTO está en
`notebooks/binary/Credit/ViT_credit_TINTO.ipynb`, celdas 184-204 (borrado en 189, inserción en 202). La tabla
[`faithfulness_by_xai_method.csv`](https://github.com/JoelR003/XAI-in-Tabular-Image-ViTs/blob/b48b7bc/Results/summary_tables/faithfulness_by_xai_method.csv)
da las AUC medias, la ganancia frente al orden aleatorio en borrado y en inserción, y
`overall_faithfulness_gain`, que es la media de las dos ganancias (se comprueba en las filas del CSV, p. ej.
`credit,TINTO,RISE`: (0.3309 + 0.2565) / 2 = 0.2937). En IG, Joel ordena con `ig_patch_support`.

**Por qué es mejor.**

- (a) **Evalúa el orden de columnas, que es lo que publica la memoria.** Los parches mezclan columnas: varias
  columnas pueden compartir celda (ratio de colisión, sección 4 del notebook) y el *blur* de TINTO pinta cada
  valor, atenuado en anillos (1/4, 1/16, 1/36, 1/64), en las celdas vecinas, así que un parche contiene trozos
  de varias columnas.
- (b) **La resolución de Joel con TINTO es dudosa.** En su código, TINTO es `pixels=8, zoom=4` (celda 24), que da
  imágenes de 32 px y, con parches de 16 px, una rejilla de 2x2: 4 parches y, con `step=2`,
  una curva con solo k = 0, 2, 4. La salida guardada del
  mismo notebook muestra imágenes de `(128, 128, 3)` (celda 42) y 64 parches (resumen del modelo), que encaja con
  un parche por celda. No sabemos cuál se ejecutó (ver `codigo/xai/README.md:70-74`); su notebook instala TINTOlib sin fijar versión (`pip install -U tintolib`,
  celdas 8-9), lo que también podría explicarlo. En el primer caso la curva
  es muy gruesa; en el segundo el parche es una celda y siguen valiendo (a) y (c).
- (c) **Volver a pintar la fila cambia a la vez la celda y el halo de la columna.** La columna se pinta con su
  media de TRAIN (en un indicador a 0 eso *añade* pintura en la celda y el halo), y el resultado es exactamente la
  imagen que daría `transform` de TINTOlib para esa fila. Pegar un parche de la imagen media deja el halo de la
  columna en los parches vecinos y mezcla valores de la imagen media con los de la fila.
- (d) **No usa la regla píxel → columna de ninguna vista.** Lo que se borra se decide en la tabla, así que el
  protocolo no está construido a favor de la vista de Joel ni de la de reparto (8.3). No es del todo neutral: con
  `option='maximum'` un indicador a 0 no pinta nada y pasarlo a su media sí pinta, y es justo lo que la vista de
  reparto no puede atribuirle (mecanismo inferido en la evidencia del ejemplo de abajo).
- (e) **TEST queda para una única evaluación final** (sección 7). Las explicaciones y su fidelidad son de
  validación.

**Salvedades que hay que contar.**

- La media de TRAIN sigue siendo una perturbación: en un indicador one-hot da una fila que no existe (p. ej. 0.3).
  La imagen es de TINTOlib, pero la fila no es de los datos.
- Con `option='maximum'`, poner una columna en su media solo cambia los píxeles donde gana; los halos de las
  vecinas siguen ahí.
- Puede favorecer a los métodos de perturbación que usan la misma referencia. La oclusión tabular usa
  exactamente la media de TRAIN; la oclusión de píxeles y RISE usan la imagen media.
- La AOPC está en unidades de logit y depende del dataset y del modelo: se comparan métodos y vistas dentro de un
  mismo dataset, no entre datasets. Siempre con su error estándar.
- Solo borrado y `k <= 10`. Una sola semilla.

**Ejemplo de lo que responde: ¿el *blur* repartido fila a fila es más fiel que la vista de Joel?** Evidencia local
(no está en el repo):
`~/.local/state/agentspaces/loops/cf487162-4815-403b-91c9-d5e0db0e2f60/evidence/tinto-blur-responsibility-comparison/FINDINGS.md`
(logs `run-crx-full.log` y `run-sick-full.log` en la misma carpeta). Condiciones: crx y Sick, partición 80/10/10
estratificada, `SEED = 64`, TINTO `pixels=8, blur=True, option='maximum', zoom=4`, `AvgPool2d(4)` + `TabCNNC` (la configuración de entonces; hoy `zoom=1` sin `AvgPool2d`),
entrenamiento completo, `k = 1..10`, crx 69/69 filas de validación y Sick 200/371, **Mac, indicativo,
confianza media**.

- En IG, EG, sus `|abs|`, RISE y la oclusión de píxeles, la vista de reparto es **menos** fiel que la de Joel en
  los dos datasets. Por ejemplo, IG en crx: AOPC 2.27 (Joel) frente a 1.78 (reparto), Δ = −0.49 ± 0.15; en Sick,
  1.38 frente a 1.05, Δ = −0.34 ± 0.03.
- En la familia CAM el reparto mejora un poco, salvo Grad-CAM en crx (−0.49 ± 0.15, unos 3 e.e.). En crx las
  mejoras de HiResCAM y Layer-CAM quedan en torno a 1 error estándar.
- Referencias: orden aleatorio 0.28 / 0.17 (crx / Sick); oclusión tabular 2.20 / 1.39.
- Con 1 época el resultado de crx se invierte: la comparación depende del modelo entrenado.
- Conclusión provisional: la vista de Joel queda como principal y el reparto como análisis de sensibilidad.
  Repetirlo en Windows antes de poner números en la memoria.

## 2. IGTD sin normalización por lote

**Qué hacemos.** `ImageRenderer` acepta `igtd_value_range` y, con `(0, 1)`, normaliza la intensidad de IGTD
con un rango fijo en lugar del mínimo y el máximo del lote
([`rendering.py:296`](../codigo/xai/rendering.py#L296); documentado en
[`rendering.py:176-180`](../codigo/xai/rendering.py#L176)). Con el `MinMaxScaler` ajustado en TRAIN, ese rango da
los ficheros que escribe TINTOlib para TRAIN: bit a bit en crx y hasta 5.7e-14 / 255 en Sick (sección 4 de
`CNN_IGTD.ipynb`). Los métodos que renderizan filas sueltas o variantes
perturbadas **se niegan a funcionar con IGTD sin rango fijo**: `tabular_occlusion`
([`attribution.py:382-383`](../codigo/xai/attribution.py#L382)) y `tabular_mean_baseline`
([`masks.py:212-213`](../codigo/xai/masks.py#L212)). Los notebooks de IGTD lo usan en la sección 4
(`ImageRenderer.from_tintolib(image_model, igtd_value_range=(0.0, 1.0))`).

**Referencia (TINTOlib 1.4.0, copiado del IGTD original).** `IGTD.__generate_image_data`, en
`TINTOlib/igtd.py:632-635`, normaliza con el mínimo y el máximo de **todo el lote** que recibe `transform`:

```python
data_2 = data_2[:, index]
max_v = np.max(data_2)
min_v = np.min(data_2)
data_2 = 255 - (data_2 - min_v) / (max_v - min_v) * 255  # So that black means high value
```

Así, la imagen de una fila depende de qué otras filas se pintan con ella: una fila sola, un lote de validación
con valores fuera del rango de TRAIN o un lote de copias perturbadas cambian la escala. El
[PR #36 de TINTOlib](https://github.com/oeg-upm/TINTOlib/pull/36) ("Fixing and Refactor IGTD", de javilecrin,
abierto) quita ese escalado: el commit
[`03322d1`](https://github.com/oeg-upm/TINTOlib/commit/03322d1) ("Uniform IGTD output matrix avoiding scaling and
inversion") borra el escalado por mínimo y máximo y las dos inversiones `255 - ...`.

**Por qué es mejor.** La imagen de una fila depende solo de esa fila y del escalador de TRAIN. Sin eso, la
oclusión tabular, la permutación o las curvas de borrado medirían en parte el cambio de escala del lote y no el
efecto de la columna.

**Evidencia.**

- Demostración (fichero de evidencia `igtd-batch-scaling-demo.log`, script `igtd_batch_scaling_demo.py`; no
  están en el repo). crx, partición 80/10/10 estratificada, `SEED = 64`, IGTD 7x7 con `max_step=1000` (la
  ordenación da igual aquí), `format="npy"`, `transform()` real de TINTOlib (`TintolibDiskRenderer`), **Mac,
  indicativo** (pero es aritmética determinista):
  - La fila 0 de validación cambia hasta **107.1 / 255** entre pintarla sola y pintarla dentro del lote de
    validación (69 filas), porque otra fila de validación llega a 1.724 en escala de TRAIN.
  - La fila 36 pintada sola por TINTOlib difiere **184.7 / 255** de la misma fila con rango fijo.
  - Con `igtd_value_range=(0, 1)` la diferencia es 0, y TRAIN coincide bit a bit con los ficheros de TINTOlib.
  - `tabular_occlusion` sin rango fijo lanza `ValueError`.
- `codigo/notebooks/binary/crx/CNN_IGTD.ipynb`, sección 4: con normalización por lote, algún píxel de validación
  cambiaría hasta 184.7 de 255. Salida guardada en el **PC con Windows**.

## 3. Otros candidatos (decidir si se quedan)

- **XAI sobre validación y no sobre TEST.** Nosotros: sección 8 de todos los notebooks; TEST solo en la sección
  7, una vez. Joel explica y mide la fidelidad sobre TEST (las 50 primeras filas de `X_test`,
  `ViT_credit_TINTO.ipynb` celdas 189 y 202). Argumento: no se elige nada mirando TEST.
- **La misma CNN para los tres métodos.** `TabCNNC` (de IGTD) sobre la rejilla nativa de cada método: TINTO y
  REFINED se generan con `zoom=1` (TINTO 8x8; REFINED crx 7x7, Sick 6x6), secciones 3 y 5 de `CNN_TINTO.ipynb` y
  `CNN_REFINED.ipynb`, igual que IGTD. Joel amplía con `zoom=16` en REFINED (una celda por parche de 16 px de su
  ViT) y con `zoom=4` en TINTO (ver (b) arriba); nuestra CNN no trabaja con parches, y el `zoom` de TINTOlib solo repite cada celda (`TINTOlib/mappingMethod.py:95`; el
  *blur* de TINTO se calcula antes, sobre la rejilla base, `tinto.py:349-357`). En TINTO solo cambia la
  primera capa densa: 208,353 parámetros en los dos datasets (rejilla 8x8), frente a 177,633 de IGTD en crx (7x7)
  y 151,009 en Sick (6x6). Equivale a que Joel use un único ViT.
- **Convención de TINTO como Joel.** Cada columna toma el valor de su celda, el *blur* se ignora y las columnas
  que comparten celda reciben el mismo valor entero. Además se imprime el ratio de colisión de Joel (1 − celdas
  ocupadas / columnas). Commit `4a008c6`, secciones 4 y 8 de `CNN_TINTO.ipynb`, con comprobación contra
  `map_heatmap_to_features` de Joel.
- **Puntuación explicada fijada con la imagen original.**
  [`resolve_target`](../codigo/xai/targets.py#L102) (`targets.py:102`) decide una vez la clase y el signo con el
  logit de la fila original (clase 0: `sign=-1`), y [`TargetSpec`](../codigo/xai/targets.py#L22)
  (`targets.py:22`) aplica esa elección a cualquier lote perturbado. Joel hace lo mismo en
  `resolve_target_score` (`xai/ViTProcessor.py:85`) y en `PatchOcclusion` resuelve una vez y puntúa fijo, así que
  la diferencia es de organización (un objeto que sirve igual para numpy y torch). Candidato débil: probablemente
  basta con una frase.
- **Reproducibilidad Mac frente a Windows.** Los notebooks de REFINED avisan de que sus salidas son de un Mac
  (sección inicial: "En otra máquina el entrenamiento puede divergir desde las primeras épocas"). Las salidas
  guardadas de `CNN_IGTD.ipynb` son del PC con Windows (rutas `C:\Users\...`). La comparación del *blur* (punto 1)
  es del Mac, y con 1 época se invierte en crx. Para la memoria: fijar en qué máquina salen los números finales y
  decir que el resto son indicativos.
