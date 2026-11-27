"""Limpieza del dataset DNA (primate splice-junction, OpenML 40670) y partición estratificada 80/10/10.

Ejecución: python cleanup.py (desde cualquier carpeta); descarga OpenML 40670, verifica su huella y escribe dna_cleaned.csv.
"""

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

SEED = 42
SCRIPT_DIR = Path(__file__).resolve().parent
CLEANED_PATH = SCRIPT_DIR / "dna_cleaned.csv"

# Procedencia fijada: OpenML "dna" v1 (StatLog). La huella es el SHA-256 de frame.to_csv(index=False) tal cual llega.
OPENML_ID = 40670
EXPECTED_SHA256 = "c4454bd9e91da64f3e70029b633aadebcf07c653b5378049fe423e0674ab7de1"
FEATURES = [f"A{i}" for i in range(180)]
RAW_TARGET = "class"
TARGET = "class"
# Pasamos 1/2/3 a 0/1/2 con un mapa fijo, como esperan las funciones de pérdida categóricas.
TARGET_MAP = {1: 0, 2: 1, 3: 2}
TARGET_NAMES = {0: "ei", 1: "ie", 2: "n"}
# Eliminamos los duplicados exactos (bits + clase), como la memoria de referencia (3002 filas);
# con False conservamos las 3186 filas de OpenML.
DROP_EXACT_DUPLICATES = True
SPLIT_SIZES = (0.8, 0.1, 0.1)


def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def frame_sha256(frame):
    """SHA-256 de frame.to_csv(index=False): la huella con la que fijamos la copia de OpenML."""
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()


def fetch_verified():
    """Descargamos OpenML 40670 (caché por defecto de scikit-learn) y paramos si su huella no coincide."""
    data = fetch_openml(data_id=OPENML_ID, as_frame=True)
    digest = frame_sha256(data.frame)
    # Usamos raise y no assert para que la comprobación siga activa con python -O.
    if digest != EXPECTED_SHA256:
        raise ValueError(f"OpenML {OPENML_ID} ha cambiado: SHA-256 {digest}")
    return data


# === 12. Limpieza determinista (sin estadísticos aprendidos) ===
def load_raw():
    """Devolvemos la tabla cruda de OpenML 40670 con la huella ya verificada."""
    return fetch_verified().frame


def clean_deterministic(raw, drop_exact_duplicates=DROP_EXACT_DUPLICATES):
    """Limpiamos sin estadísticos aprendidos: bits a enteros 0/1, objetivo 0..2 al final y duplicados exactos fuera."""
    df = pd.DataFrame({col: raw[col].astype(int) for col in FEATURES})
    df[TARGET] = raw[RAW_TARGET].astype(int).map(TARGET_MAP)
    # Verificamos el esquema en vez de corregirlo: un bit fuera de {0,1} o un triple con dos unos no tiene lectura válida.
    triples = df[FEATURES].to_numpy().reshape(len(df), -1, 3).sum(axis=2)
    if not (df[FEATURES].isin([0, 1]).all().all() and (triples <= 1).all() and df[TARGET].notna().all()):
        raise ValueError("Esquema DNA inválido: bits fuera de {0,1}, triple con más de un 1 o clase desconocida")
    if drop_exact_duplicates:
        # Quitamos duplicados sobre bits + clase: un mismo patrón con dos etiquetas no es una copia y se conserva.
        df = df.drop_duplicates().reset_index(drop=True)
    # Guardamos todo como int64 y el objetivo al final, porque TINTOlib lo toma de la última columna.
    return df[FEATURES + [TARGET]].astype("int64")


# === 13. Partición estratificada 80/10/10 y comprobación de columnas ===
def split_train_val_test(df, seed=SEED, sizes=SPLIT_SIZES):
    """Partimos en train/val/test estratificando por la clase, con la semilla del proyecto."""
    train_size, val_size, test_size = sizes
    train, rest = train_test_split(df, test_size=val_size + test_size, stratify=df[TARGET], random_state=seed)
    val, test = train_test_split(rest, test_size=test_size / (val_size + test_size), stratify=rest[TARGET],
                                 random_state=seed)
    return train, val, test


class DnaPreprocessor:
    """No aprende ningún estadístico: fija en TRAIN el orden de columnas y valida cualquier partición.

    No imputamos ni escalamos (no hay ausentes y los bits ya son 0/1); TINTOlib escala ajustándose en TRAIN.
    Lo mantenemos por simetría con los demás datasets y porque el orden de columnas define el mapa de píxeles.
    """

    def fit(self, train):
        self.columns_ = [c for c in train.columns if c != TARGET]
        if self.columns_ != FEATURES:
            raise ValueError("TRAIN no tiene las 180 columnas A0..A179 en orden")
        return self

    def transform(self, df):
        missing = [c for c in self.columns_ if c not in df.columns]
        if missing:
            raise ValueError(f"Faltan columnas: {missing[:5]}")
        out = df[self.columns_ + ([TARGET] if TARGET in df.columns else [])].copy()
        if not out[self.columns_].isin([0, 1]).all().all():
            raise ValueError("Hay bits fuera de {0,1}")
        # Dejamos el objetivo al final porque TINTOlib lo toma de la última columna.
        return out

    def fit_transform(self, train):
        return self.fit(train).transform(train)


def run_cleanup():
    section("12. Limpieza determinista")
    raw = load_raw()
    print(f"Crudo: {raw.shape}; SHA-256 verificado")
    cleaned = clean_deterministic(raw)
    print(f"Limpio: {cleaned.shape}; DROP_EXACT_DUPLICATES={DROP_EXACT_DUPLICATES}; "
          f"eliminadas {len(raw) - len(cleaned)} filas duplicadas")
    print(f"Cambios: bits categóricos '0'/'1' -> int64; clase 1/2/3 -> 0/1/2 {TARGET_NAMES}; objetivo al final; "
          "sin recodificar, sin one-hot y sin escalar")
    print(f"Objetivo: { {int(k): int(v) for k, v in cleaned[TARGET].value_counts().sort_index().items()} }; "
          f"última columna: {cleaned.columns[-1]}; dtypes: {cleaned.dtypes.value_counts().to_dict()}")
    print(f"Patrones de bits repetidos que quedan (etiqueta distinta): {int(cleaned[FEATURES].duplicated().sum())}")
    cleaned.to_csv(CLEANED_PATH, index=False)
    print(f"Guardado {CLEANED_PATH.name} ({len(cleaned)} filas x {cleaned.shape[1]} columnas); "
          f"SHA-256 {hashlib.sha256(CLEANED_PATH.read_bytes()).hexdigest()}")

    section("13. Demostración de la partición 80/10/10 y del preprocesado")
    # Releemos el CSV limpio para demostrar que todo funciona desde el fichero entregado.
    data = pd.read_csv(CLEANED_PATH)
    train, val, test = split_train_val_test(data)
    preprocessor = DnaPreprocessor().fit(train)
    parts = {"train": preprocessor.transform(train), "val": preprocessor.transform(val), "test": preprocessor.transform(test)}
    for name, part in parts.items():
        shares = part[TARGET].value_counts(normalize=True).sort_index().round(3).to_dict()
        print(f"{name}: {part.shape}, proporción de clases {shares}")
    print(f"Columnas iguales en las tres particiones: {len({tuple(p.columns) for p in parts.values()}) == 1}; "
          f"objetivo al final: {all(p.columns[-1] == TARGET for p in parts.values())}")
    # Medimos solapamiento de patrones entre particiones: tras quitar duplicados solo puede venir del patrón en conflicto.
    train_profiles = set(map(tuple, train[FEATURES].values))
    for name, part in [("val", val), ("test", test)]:
        overlap = sum(tuple(r) in train_profiles for r in part[FEATURES].values)
        print(f"Filas de {name} con el mismo patrón de bits que alguna de train: {overlap}")
    print(f"Índices de test (primeros 5) para reproducibilidad: {test.index[:5].tolist()}")


if __name__ == "__main__":
    run_cleanup()
