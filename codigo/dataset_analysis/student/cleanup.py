"""Limpieza del dataset Student Performance, curso de portugués (OpenML 44967) y partición estratificada 80/10/10.

Ejecución: python cleanup.py (desde cualquier carpeta); lee datasets/student_performance_por.csv, verifica sus huellas
y escribe student_cleaned.csv.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

SEED = 42
SCRIPT_DIR = Path(__file__).resolve().parent
RAW_PATH = SCRIPT_DIR / ".." / ".." / "datasets" / "student_performance_por.csv"
CLEANED_PATH = SCRIPT_DIR / "student_cleaned.csv"

TARGET = "G3"
# G1 y G2 son las notas del primer y segundo periodo: casi el propio objetivo, así que las quitamos (OpenML las ignora).
LEAKY_COLUMNS = ["G1", "G2"]
# Variables de dos niveles con su codificación fija 0/1: el primer nivel alfabético vale 0, como un drop-first.
BINARY_MAPS = {
    "school": {"GP": 0, "MS": 1},
    "sex": {"F": 0, "M": 1},
    "address": {"R": 0, "U": 1},
    "famsize": {"GT3": 0, "LE3": 1},
    "Pstatus": {"A": 0, "T": 1},
    **{c: {"no": 0, "yes": 1} for c in ["schoolsup", "famsup", "paid", "activities", "nursery", "higher",
                                         "internet", "romantic"]},
}
# Niveles documentados (UCI student.txt y cabecera del ARFF); fijos, no dependen de los datos.
NOMINAL_LEVELS = {
    "Mjob": ["at_home", "health", "other", "services", "teacher"],
    "Fjob": ["at_home", "health", "other", "services", "teacher"],
    "reason": ["course", "home", "other", "reputation"],
    "guardian": ["father", "mother", "other"],
}
# Rangos documentados de las numéricas (enteras); las escalas 1-5 son ordinales tipo Likert.
NUMERIC_RANGES = {
    "age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4), "traveltime": (1, 4), "studytime": (1, 4),
    "failures": (0, 4), "famrel": (1, 5), "freetime": (1, 5), "goout": (1, 5), "Dalc": (1, 5), "Walc": (1, 5),
    "health": (1, 5), "absences": (0, 93), "G1": (0, 20), "G2": (0, 20), "G3": (0, 20),
}
COLUMNS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason",
           "guardian", "traveltime", "studytime", "failures", "schoolsup", "famsup", "paid", "activities", "nursery",
           "higher", "internet", "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
           "G1", "G2", "G3"]
NUMERIC = [c for c in NUMERIC_RANGES if c not in LEAKY_COLUMNS + [TARGET]]
BINARY = list(BINARY_MAPS)
NOMINAL = list(NOMINAL_LEVELS)

# Huellas fijadas del fichero y del DataFrame (to_csv(index=False) tal como se lee); si cambian, paramos.
EXPECTED_FILE_SHA256 = "3fb408fe4b66d4cdb90ad4ec5e3fb6de94ba662d0471a3d46c03da483069f76b"
EXPECTED_FRAME_SHA256 = "3fb408fe4b66d4cdb90ad4ec5e3fb6de94ba662d0471a3d46c03da483069f76b"
EXPECTED_SHAPE = (649, 33)

SPLIT_SIZES = (0.8, 0.1, 0.1)
# Estratificamos por deciles de G3 > 0 (las notas repetidas dejan 9 intervalos) y damos a G3 = 0 su propio estrato.
STRATIFY_BINS = 10

# === 11. Limpieza determinista (sin estadísticos aprendidos) ===
# Eliminamos los duplicados exactos en todas las columnas, como en todos los datasets del proyecto.
DROP_EXACT_DUPLICATES = True


def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def frame_sha256(frame):
    """SHA-256 de frame.to_csv(index=False): la huella con la que fijamos el DataFrame."""
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()


def load_raw(path=RAW_PATH):
    """Leemos el CSV convertido del ARFF de OpenML 44967 y comprobamos forma, columnas y las dos huellas."""
    file_digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    df = pd.read_csv(path)
    digest = frame_sha256(df)
    # Usamos raise y no assert para que la comprobación siga activa con python -O.
    if (file_digest != EXPECTED_FILE_SHA256 or digest != EXPECTED_FRAME_SHA256 or df.shape != EXPECTED_SHAPE
            or list(df.columns) != COLUMNS):
        raise ValueError(f"student_performance_por.csv ha cambiado: forma {df.shape}, SHA-256 {file_digest} / {digest}")
    return df


def validate_levels(df, binary_encoded=False):
    """Paramos ante niveles o rangos no documentados: crearían columnas o valores inventados."""
    for col, mapping in BINARY_MAPS.items():
        allowed = set(mapping.values()) if binary_encoded else set(mapping)
        if not set(df[col].dropna()) <= allowed:
            raise ValueError(f"{col} tiene niveles fuera de {list(mapping)}")
    for col, levels in NOMINAL_LEVELS.items():
        if not set(df[col].dropna()) <= set(levels):
            raise ValueError(f"{col} tiene niveles fuera de {levels}")
    for col, (lo, hi) in NUMERIC_RANGES.items():
        if col in df.columns:
            x = df[col].dropna()
            if not ((x >= lo) & (x <= hi) & (x == x.round())).all():
                raise ValueError(f"{col} se sale del rango entero [{lo}, {hi}]")


def clean_deterministic(raw, drop_exact_duplicates=DROP_EXACT_DUPLICATES):
    """Limpiamos sin ajustar nada: validamos niveles, binarias a 0/1 fijo, quitamos G1/G2, duplicados y objetivo al final."""
    df = raw.copy()
    validate_levels(df)
    for col, mapping in BINARY_MAPS.items():
        df[col] = df[col].map(mapping).astype("Int64")
    if drop_exact_duplicates:
        before = len(df)
        # Buscamos duplicados en las 33 columnas originales, antes de quitar G1/G2 y antes de partir.
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"  Duplicados exactos eliminados (33 columnas): {before - len(df)}")
    df = df.drop(columns=LEAKY_COLUMNS)
    # Las nominales siguen como texto: el one-hot lo hace StudentPreprocessor con los niveles fijos.
    # Dejamos el objetivo al final porque TINTOlib lo toma de la última columna.
    return df[[c for c in df.columns if c != TARGET] + [TARGET]]


def make_strata(y, n_bins=STRATIFY_BINS):
    """Estratos de partición: G3 = 0 aparte y deciles del resto; solo deciden a qué partición va cada fila."""
    strata = pd.Series(0, index=y.index)
    positive = y > 0
    strata[positive] = 1 + pd.qcut(y[positive], n_bins, labels=False, duplicates="drop")
    return strata


def split_train_val_test(df, seed=SEED, sizes=SPLIT_SIZES, n_bins=STRATIFY_BINS):
    """Partimos 80/10/10 estratificando por G3 (n_bins = None desactiva la estratificación)."""
    _, val_size, test_size = sizes
    strata = make_strata(df[TARGET], n_bins) if n_bins else None
    train, rest = train_test_split(df, test_size=val_size + test_size, stratify=strata, random_state=seed)
    rest_strata = strata.loc[rest.index] if n_bins else None
    val, test = train_test_split(rest, test_size=test_size / (val_size + test_size), stratify=rest_strata,
                                 random_state=seed)
    return train, val, test


# === 12. Preprocesado ajustado en TRAIN (no se guarda en student_cleaned.csv) ===
class StudentPreprocessor:
    """Imputamos con estadísticos de TRAIN (si hiciera falta) y hacemos one-hot fijo de las 4 nominales.

    Dejamos el escalado a TINTOlib: su transformer se ajusta en fit() con TRAIN y se reutiliza en transform().
    """

    def __init__(self, drop_first=True):
        # drop_first = True quita el primer nivel de cada nominal y da las 39 variables de la memoria de referencia.
        self.drop_first = drop_first

    def fit(self, train):
        features = train.drop(columns=TARGET, errors="ignore")
        validate_levels(features, binary_encoded=True)
        # Guardamos medianas (numéricas) y modas (binarias y nominales) de TRAIN; hoy no hay ningún ausente.
        self.medians_ = {c: float(features[c].median()) for c in NUMERIC}
        self.modes_ = {c: features[c].mode().iloc[0] for c in BINARY + NOMINAL}
        self.levels_ = {c: (lv[1:] if self.drop_first else list(lv)) for c, lv in NOMINAL_LEVELS.items()}
        self.columns_ = self.transform(train.iloc[:0]).columns.tolist()
        return self

    def transform(self, df):
        out = df.copy()
        validate_levels(out.drop(columns=TARGET, errors="ignore"), binary_encoded=True)
        for col, value in {**self.medians_, **self.modes_}.items():
            out[col] = out[col].fillna(value)
        # One-hot con los niveles documentados, no con los vistos: las tres particiones tienen las mismas columnas.
        for col, levels in self.levels_.items():
            position = out.columns.get_loc(col)
            for k, level in enumerate(levels):
                out.insert(position + 1 + k, f"{col}_{level}", (out[col] == level).astype(float))
            out = out.drop(columns=col)
        for col in [c for c in out.columns if c != TARGET]:
            out[col] = out[col].astype(float)
        if TARGET in out.columns:
            out = out[[c for c in out.columns if c != TARGET] + [TARGET]]
        # Aceptamos particiones con o sin objetivo: comparamos solo las variables con las fijadas en TRAIN.
        features = [c for c in out.columns if c != TARGET]
        if hasattr(self, "columns_") and features != [c for c in self.columns_ if c != TARGET]:
            raise ValueError("Las columnas no coinciden con las fijadas en TRAIN")
        return out

    def fit_transform(self, train):
        return self.fit(train).transform(train)


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    err = y_true - np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    r2 = float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2))
    return {"RMSE": round(rmse, 3), "MAE": round(mae, 3), "R2": round(r2, 3)}


def run_cleanup():
    section("11. Limpieza determinista")
    raw = load_raw()
    print(f"Crudo: {raw.shape}, ausentes totales: {int(raw.isna().sum().sum())}")
    cleaned = clean_deterministic(raw)
    print(f"Limpio: {cleaned.shape}; columnas: {list(cleaned.columns)}")
    print(f"DROP_EXACT_DUPLICATES={DROP_EXACT_DUPLICATES}; filas eliminadas en total: {len(raw) - len(cleaned)}; "
          f"duplicados en las 30 variables sin G1/G2/G3: {int(cleaned.drop(columns=TARGET).duplicated().sum())}")
    print("Cambios: 13 binarias a 0/1 fijo; G1 y G2 eliminadas; Mjob, Fjob, reason y guardian siguen como texto "
          "(one-hot en el preprocesado); G3 = 0 se conserva; objetivo al final")
    cleaned.to_csv(CLEANED_PATH, index=False)
    print(f"Guardado {CLEANED_PATH.name} ({len(cleaned)} filas x {cleaned.shape[1]} columnas); "
          f"SHA-256 {hashlib.sha256(CLEANED_PATH.read_bytes()).hexdigest()}")

    section("12. Partición, preprocesado ajustado en TRAIN y líneas base (solo validación)")
    # Releemos el CSV limpio para demostrar que el preprocesado funciona desde el fichero entregado.
    data = pd.read_csv(CLEANED_PATH)
    # Apartamos TEST: solo cuenta en la estratificación; no lo puntuamos ni lo describimos.
    # Evaluar en TEST requiere nuestro visto bueno previo.
    train, val, test = split_train_val_test(data)
    print(f"Partición 80/10/10 (semilla {SEED}, estratificada por G3 = 0 y deciles del resto, "
          f"{make_strata(data[TARGET]).nunique() - 1} intervalos tras unir empates): "
          f"train={len(train)}, val={len(val)}, apartadas={len(test)} (sin evaluar)")
    print(f"Estratos: {make_strata(data[TARGET]).value_counts().sort_index().to_dict()}")
    for name, part in [("train", train), ("val", val)]:
        y = part[TARGET]
        print(f"  {name}: media {y.mean():.2f}, mediana {y.median():.1f}, desv {y.std():.2f}, "
              f"G3=0: {int((y == 0).sum())}, school=MS: {int(part['school'].sum())}")
    # Comparamos con la partición sin estratificar en 200 semillas: dispersión de la media y de los G3 = 0 en val.
    spread = {}
    for label, bins in [("estratificada", STRATIFY_BINS), ("aleatoria", None)]:
        vals = [split_train_val_test(data, seed=s, n_bins=bins)[1][TARGET] for s in range(200)]
        zeros = np.array([(v == 0).sum() for v in vals])
        spread[label] = {"desv_media_val": round(float(np.std([v.mean() for v in vals])), 3),
                         "val_sin_G3=0_%": round(100 * float((zeros == 0).mean()), 1),
                         "rango_G3=0": [int(zeros.min()), int(zeros.max())]}
    print(f"200 semillas (validación): {spread}")
    ks = stats.ks_2samp(train[TARGET], val[TARGET])
    print(f"KS train frente a val (semilla {SEED}): D={ks.statistic:.3f}, p={ks.pvalue:.3f}")

    preprocessor = StudentPreprocessor().fit(train)
    train_ready, val_ready = (preprocessor.transform(p) for p in (train, val))
    print(f"Train {train.shape} -> {train_ready.shape}; Val {val.shape} -> {val_ready.shape}")
    print(f"Columnas ({len(preprocessor.columns_) - 1} variables + objetivo): {preprocessor.columns_}")
    print(f"NaN tras transformar: {int(train_ready.isna().sum().sum() + val_ready.isna().sum().sum())}; "
          f"columnas iguales en train y val: {list(train_ready.columns) == list(val_ready.columns)}")
    full = StudentPreprocessor(drop_first=False).fit(train)
    print(f"Variante sin drop-first: {full.transform(val).shape[1] - 1} variables")

    # Línea base 1: predecimos siempre la media de TRAIN; un modelo útil tiene que bajar de este RMSE.
    mean_pred = float(train[TARGET].mean())
    print(f"Media de G3 en TRAIN: {mean_pred:.3f}")
    print(f"  Predictor de la media, val: {regression_metrics(val[TARGET], np.full(len(val), mean_pred))}")
    # Línea base 2: regresión lineal ajustada en TRAIN sobre las 39 variables, puntuada solo en validación.
    model = LinearRegression().fit(train_ready.drop(columns=TARGET), train_ready[TARGET])
    pred = model.predict(val_ready.drop(columns=TARGET))
    print(f"  Regresión lineal (39 variables), val: {regression_metrics(val_ready[TARGET], pred)}")
    nonzero = (val_ready[TARGET] > 0).to_numpy()
    print(f"    val sin las filas G3 = 0 ({int((~nonzero).sum())} fuera): "
          f"{regression_metrics(val_ready[TARGET].to_numpy()[nonzero], pred[nonzero])}")
    print("Memoria de referencia (su propia partición y semilla, no comparable con validación): "
          "RMSE 2.2625 (REFINED), 2.3187 (IGTD), 2.3962 (TINTO)")


if __name__ == "__main__":
    run_cleanup()
