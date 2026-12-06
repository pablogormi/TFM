# Métodos de transformación de datos tabulares en imágenes sintéticas: experimentos y explicabilidad
## Introducción

Esta subcarpeta contiene los experimentos realizados durante el 
transcurso del TFM, junto con los resultados de aplicar técnicas 
de explicabilidad a los modelos resultantes.

## Descripción de los contenidos

A continuación se da una explicación de los contenidos de esta subcarpeta:
- [`xai`](./xai/): librería integrada que implementa las principales funciones 
de explicabilidad utilizadas a lo largo del TFM. Para más información, ver
[`xai/README.md`](./xai/README.md). Agradecimientos especiales a Joel Roca, ya
que su [repositorio de código](https://github.com/JoelR003/XAI-in-Tabular-Image-ViTs/tree/main/xai) 
ha influenciado en gran medida esta librería.
- [`datasets`](./datasets/): carpeta que contiene los datasets sin pre-procesar.
- [`dataset_analysis`](./dataset_analysis/): carpeta que contiene los análisis 
y limpieza de los datasets a utilizar. Cada carpeta contiene:
   - `<dataset>_analysis.ipynb`: notebook con gráficos que explica los análisis 
   realizados y las decisiones tomadas en base a los resultados obtenidos.
   - `<dataset>_analysis.py`: contiene el mismo código que el notebook pero en script,
   lo que permite ejecutarlo rápidamente. Las imágenes generadas se guardan en `img/`.
   - `cleanup.py`: realiza la limpieza del dataset, generando `<dataset>_cleaned.csv`.
- [`notebooks/`](./notebooks/): carpeta que contiene los notebooks para entrenar y
generar gráficos de explicabilidad de los modelos sobre los distintos datasets.
Se divide en subcarpetas por el objetivo (clasificación binaria, multiclase o regresión)
y por dataset.

## Requisitos
Los requisitos se encuentran en `requirements.txt`. Para instalarlos, se puede ejecutar
```bash
pip install -r requirements.txt
```

## Reproducibilidad

Cada notebook establece una semilla fija al comienzo, lo que permite reproducir
los resultados obtenidos. 