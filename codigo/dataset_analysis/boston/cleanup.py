"""Limpieza del dataset Boston Housing (housing.csv, igual a OpenML 531) y partición estratificada 80/10/10.

Ejecución: python cleanup.py (desde cualquier carpeta); lee datasets/housing.csv, verifica sus huellas y escribe boston_cleaned.csv.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
# scipy llega como dependencia de scikit-learn; solo lo usamos para el KS y la asimetría de la demostración.
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

SEED = 42
SCRIPT_DIR = Path(__file__).resolve().parent
RAW_PATH = SCRIPT_DIR / ".." / ".." / "datasets" / "housing.csv"
CLEANED_PATH = SCRIPT_DIR / "boston_cleaned.csv"

COLUMNS = ["CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT", "MEDV"]
TARGET = "MEDV"
FEATURES = [c for c in COLUMNS if c != TARGET]

# Huellas fijadas del fichero y del DataFrame (to_csv(index=False) tras poner nombres); si cambian, paramos.
EXPECTED_FILE_SHA256 = "baadf72995725d76efe787b664e1f083388c79ba21ef9a7990d87f774184735a"
EXPECTED_FRAME_SHA256 = "d0a8dba1d66346fb31288ad7f629f78c7a9709e5d8a2b0eff718aa352bad1b48"
EXPECTED_SHAPE = (506, 14)

SPLIT_SIZES = (0.8, 0.1, 0.1)
# Estratificamos por deciles de MEDV para que val y test (51 filas cada uno) tengan la misma forma del objetivo.
STRATIFY_BINS = 10

# === 11. Limpieza determinista (sin estadísticos aprendidos) ===
# Eliminamos los duplicados exactos como en todos los datasets del proyecto; Boston no tiene ninguno.
DROP_EXACT_DUPLICATES = True
INTEGER_COLUMNS = ["CHAS", "RAD"]
# Niveles documentados de RAD (boston.names y OpenML 531); fijos, no dependen de los datos.
RAD_LEVELS = [1, 2, 3, 4, 5, 6, 7, 8, 24]
# Aplicamos log1p a las no negativas con asimetría > 1.4 donde la reduce, la misma regla que en crx.
# Solo CRIM la cumple sin ser inflada de ceros: ZN (74 % de ceros) quedaría bimodal, como A14 en crx.
LOG_COLUMNS = ["CRIM"]


def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def frame_sha256(frame):
    """SHA-256 de frame.to_csv(index=False): la huella con la que fijamos el DataFrame."""
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()


def load_raw(path=RAW_PATH):
    """Leemos housing.csv (espacios, sin cabecera), ponemos los 14 nombres y comprobamos las dos huellas."""
    file_digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    digest = frame_sha256(df)
    # Usamos raise y no assert para que la comprobación siga activa con python -O.
    if file_digest != EXPECTED_FILE_SHA256 or digest != EXPECTED_FRAME_SHA256 or df.shape != EXPECTED_SHAPE:
        raise ValueError(f"housing.csv ha cambiado: forma {df.shape}, SHA-256 {file_digest} / {digest}")
    return df


def clean_deterministic(raw, drop_exact_duplicates=DROP_EXACT_DUPLICATES):
    """Limpiamos sin ajustar nada: tipos, niveles válidos, duplicados exactos y objetivo al final."""
    df = raw.copy()
    for col in INTEGER_COLUMNS:
        if not np.allclose(df[col], df[col].round()):
            raise ValueError(f"{col} tiene valores no enteros")
        df[col] = df[col].round().astype(int)
    # Paramos ante niveles no documentados: un valor nuevo de RAD crearía una columna one-hot inventada.
    if not set(df["CHAS"]) <= {0, 1} or not set(df["RAD"]) <= set(RAD_LEVELS):
        raise ValueError("CHAS o RAD tienen niveles fuera de los documentados")
    if df.isna().any().any():
        raise ValueError("housing.csv no debería tener ausentes")
    if drop_exact_duplicates:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"  Duplicados exactos eliminados: {before - len(df)}")
    # Dejamos el objetivo al final porque TINTOlib lo toma de la última columna.
    return df[[c for c in df.columns if c != TARGET] + [TARGET]]


def split_train_val_test(df, seed=SEED, sizes=SPLIT_SIZES, n_bins=STRATIFY_BINS):
    """Partimos 80/10/10 estratificando por deciles de MEDV (n_bins = None desactiva la estratificación)."""
    _, val_size, test_size = sizes
    # Los cortes son cuantiles del objetivo: solo deciden a qué partición va cada fila, no entran en el modelo.
    strata = pd.qcut(df[TARGET], n_bins, labels=False, duplicates="drop") if n_bins else None
    train, rest = train_test_split(df, test_size=val_size + test_size, stratify=strata, random_state=seed)
    rest_strata = strata.loc[rest.index] if n_bins else None
    val, test = train_test_split(rest, test_size=test_size / (val_size + test_size), stratify=rest_strata,
                                 random_state=seed)
    return train, val, test


# === 12. Preprocesado ajustado en TRAIN (no se guarda en boston_cleaned.csv) ===
class BostonPreprocessor:
    """Imputamos las numéricas (si hiciera falta), aplicamos log1p opcional y one-hot fijo de RAD; se ajusta en TRAIN.

    Dejamos el escalado a TINTOlib: su transformer se ajusta en fit() con TRAIN y se reutiliza en transform().
    """

    def __init__(self, log_columns=LOG_COLUMNS, drop_first=True):
        # Con log_columns = [] dejamos todas las numéricas en bruto, como la memoria de referencia.
        self.log_columns = list(log_columns)
        # drop_first = True quita RAD_1 y da las 20 columnas de la memoria de referencia; False da 21.
        self.drop_first = drop_first

    def fit(self, train):
        features = train.drop(columns=TARGET, errors="ignore")
        # Guardamos medianas de TRAIN por si una partición futura trae ausentes; hoy no hay ninguno.
        self.medians_ = {c: float(features[c].median()) for c in features.columns if c != "RAD"}
        self.rad_levels_ = RAD_LEVELS[1:] if self.drop_first else list(RAD_LEVELS)
        self.columns_ = self.transform(train.iloc[:0]).columns.tolist()
        return self

    def transform(self, df):
        out = df.copy()
        # Un RAD ausente caería sin aviso en la categoría de referencia (RAD_1), así que paramos.
        if out["RAD"].isna().any() or not set(out["RAD"]) <= set(RAD_LEVELS):
            raise ValueError("RAD trae un ausente o un nivel no documentado")
        for col, value in self.medians_.items():
            out[col] = out[col].astype(float).fillna(value)
        for col in self.log_columns:
            out[col] = np.log1p(out[col])
        # One-hot con los niveles documentados, no con los vistos: train y test tienen siempre las mismas columnas.
        for level in self.rad_levels_:
            out[f"RAD_{level}"] = (out["RAD"] == level).astype(float)
        out = out.drop(columns="RAD")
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
    err = np.asarray(y_true) - np.asarray(y_pred)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    r2 = float(1 - np.sum(err ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
    return {"RMSE": round(rmse, 3), "MAE": round(mae, 3), "R2": round(r2, 3)}


def run_cleanup():
    section("11. Limpieza determinista")
    raw = load_raw()
    print(f"Crudo: {raw.shape}, ausentes totales: {int(raw.isna().sum().sum())}")
    cleaned = clean_deterministic(raw)
    print(f"Limpio: {cleaned.shape}; columnas: {list(cleaned.columns)}")
    print(f"DROP_EXACT_DUPLICATES={DROP_EXACT_DUPLICATES}; filas eliminadas en total: {len(raw) - len(cleaned)}")
    print("Cambios: nombres de StatLib; CHAS y RAD enteros; RAD se queda en bruto (one-hot en el preprocesado); "
          "B y MEDV=50 se conservan; objetivo al final")
    cleaned.to_csv(CLEANED_PATH, index=False)
    print(f"Guardado {CLEANED_PATH.name} ({len(cleaned)} filas x {cleaned.shape[1]} columnas); "
          f"SHA-256 {hashlib.sha256(CLEANED_PATH.read_bytes()).hexdigest()}")

    section("12. Partición, preprocesado ajustado en TRAIN y líneas base")
    # Releemos el CSV limpio para demostrar que el preprocesado funciona desde el fichero entregado.
    data = pd.read_csv(CLEANED_PATH)
    train, val, test = split_train_val_test(data)
    print(f"Partición 80/10/10 (semilla {SEED}, estratificada por {STRATIFY_BINS} deciles de MEDV): "
          f"train={len(train)}, val={len(val)}, test={len(test)}")
    for name, part in [("train", train), ("val", val), ("test", test)]:
        y = part[TARGET]
        print(f"  {name}: media {y.mean():.2f}, mediana {y.median():.2f}, desv {y.std():.2f}, "
              f"MEDV=50: {int((y == 50).sum())}, CHAS=1: {int(part['CHAS'].sum())}, "
              f"niveles RAD: {sorted(part['RAD'].unique().tolist())}")
    # Comparamos con la partición sin estratificar en 200 semillas: dispersión de la media de test.
    spread = {}
    for label, bins in [("estratificada", STRATIFY_BINS), ("aleatoria", None)]:
        means = [split_train_val_test(data, seed=s, n_bins=bins)[2][TARGET].mean() for s in range(200)]
        spread[label] = round(float(np.std(means)), 3)
    print(f"Desviación de la media de MEDV en test entre 200 semillas: {spread}")
    ks = stats.ks_2samp(train[TARGET], test[TARGET])
    print(f"KS train frente a test (semilla {SEED}): D={ks.statistic:.3f}, p={ks.pvalue:.3f}")

    preprocessor = BostonPreprocessor().fit(train)
    train_ready, val_ready, test_ready = (preprocessor.transform(p) for p in (train, val, test))
    print(f"Train {train.shape} -> {train_ready.shape}; Val {val.shape} -> {val_ready.shape}; "
          f"Test {test.shape} -> {test_ready.shape}")
    print(f"Columnas ({len(preprocessor.columns_) - 1} variables + objetivo): {preprocessor.columns_}")
    print(f"log1p en: {preprocessor.log_columns}; asimetría de CRIM en train: bruta {stats.skew(train['CRIM']):.2f}, "
          f"tras log1p {stats.skew(train_ready['CRIM']):.2f}")
    print(f"NaN tras transformar: {int(sum(p.isna().sum().sum() for p in (train_ready, val_ready, test_ready)))}; "
          f"columnas iguales en las tres particiones: "
          f"{list(train_ready.columns) == list(val_ready.columns) == list(test_ready.columns)}")
    full = BostonPreprocessor(drop_first=False).fit(train)
    print(f"Variante sin drop-first: {full.transform(test).shape[1] - 1} variables")

    # Línea base 1: predecimos siempre la media de TRAIN; un modelo útil tiene que bajar de este RMSE.
    mean_pred = float(train[TARGET].mean())
    print(f"Media de MEDV en TRAIN: {mean_pred:.3f}")
    for name, part in [("val", val), ("test", test)]:
        print(f"  Predictor de la media, {name}: {regression_metrics(part[TARGET], np.full(len(part), mean_pred))}")
    # Línea base 2: regresión lineal ajustada en TRAIN sobre las 20 columnas (con y sin log1p en CRIM).
    for label, prep in [("log1p(CRIM)", preprocessor), ("sin log", BostonPreprocessor(log_columns=[]).fit(train))]:
        tr = prep.transform(train)
        model = LinearRegression().fit(tr.drop(columns=TARGET), tr[TARGET])
        for name, part in [("val", val), ("test", test)]:
            ready = prep.transform(part)
            pred = model.predict(ready.drop(columns=TARGET))
            print(f"  Regresión lineal ({label}), {name}: {regression_metrics(part[TARGET], pred)}")
    print("Tesis de referencia (otro modelo y otra semilla): RMSE test 3.91 (REFINED), 4.68 (IGTD), 5.91 (TINTO)")


if __name__ == "__main__":
    run_cleanup()
