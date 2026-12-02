"""Análisis exploratorio del dataset Student Performance, curso de portugués (Cortez y Silva, 2008; regresión) seguido de su limpieza.

Ejecución: python student_analysis.py (desde cualquier carpeta); genera las figuras en img/ y, con cleanup.py, escribe student_cleaned.csv.
"""

# === 0. Configuración ===
import hashlib
import importlib.util
import sys
from pathlib import Path

import matplotlib

# Usamos el backend Agg para poder ejecutar el script sin entorno gráfico.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

# La limpieza vive solo en cleanup.py: la cargamos por ruta (sin tocar sys.path) y sin escribir __pycache__.
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("student_cleanup", Path(__file__).resolve().parent / "cleanup.py")
student_cleanup = importlib.util.module_from_spec(_spec)
sys.modules["student_cleanup"] = student_cleanup
_spec.loader.exec_module(student_cleanup)
run_cleanup, section, frame_sha256 = student_cleanup.run_cleanup, student_cleanup.section, student_cleanup.frame_sha256

SEED = student_cleanup.SEED
SCRIPT_DIR = Path(__file__).resolve().parent
IMG_DIR = SCRIPT_DIR / "img"
DPI = 200
OPENML_ID = 44967

# Columnas, niveles y huellas los define cleanup.py: una sola fuente para ambos.
TARGET, LEAKY, COLUMNS = student_cleanup.TARGET, student_cleanup.LEAKY_COLUMNS, student_cleanup.COLUMNS
BINARY, NOMINAL, NUMERIC = student_cleanup.BINARY, student_cleanup.NOMINAL, student_cleanup.NUMERIC
BINARY_MAPS, NOMINAL_LEVELS = student_cleanup.BINARY_MAPS, student_cleanup.NOMINAL_LEVELS
RAW_PATH, EXPECTED_SHAPE = student_cleanup.RAW_PATH, student_cleanup.EXPECTED_SHAPE
# Escalas ordinales codificadas (UCI student.txt): las tratamos como numéricas, igual que la referencia.
ORDINAL = ["Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime", "goout", "Dalc", "Walc",
           "health"]
COUNT = ["age", "absences"]

# Descripciones de UCI (student.txt) para las etiquetas de las figuras.
LABELS = {
    "school": "Escuela (0 GP, 1 MS)", "sex": "Sexo (0 F, 1 M)", "age": "Edad (años)",
    "address": "Domicilio (0 rural, 1 urbano)", "famsize": "Tamaño familia (0 >3, 1 ≤3)",
    "Pstatus": "Padres (0 separados, 1 juntos)", "Medu": "Estudios madre (0-4)", "Fedu": "Estudios padre (0-4)",
    "Mjob": "Trabajo madre", "Fjob": "Trabajo padre", "reason": "Motivo de elección", "guardian": "Tutor",
    "traveltime": "Trayecto (1-4)", "studytime": "Estudio semanal (1-4)", "failures": "Suspensos previos (0-3+)",
    "schoolsup": "Apoyo escolar extra", "famsup": "Apoyo familiar", "paid": "Clases pagadas",
    "activities": "Extraescolares", "nursery": "Fue a guardería", "higher": "Quiere estudios superiores",
    "internet": "Internet en casa", "romantic": "Tiene pareja", "famrel": "Relación familiar (1-5)",
    "freetime": "Tiempo libre (1-5)", "goout": "Salir con amigos (1-5)", "Dalc": "Alcohol laborables (1-5)",
    "Walc": "Alcohol fin de semana (1-5)", "health": "Salud (1-5)", "absences": "Faltas de asistencia",
    "G1": "G1 (nota 1.er periodo)", "G2": "G2 (nota 2.º periodo)", "G3": "G3 (nota final, 0-20)",
}

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
ACCENT = "#2a78d6"
ACCENT_2 = "#eb6834"
ACCENT_3 = "#159f7c"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": INK_SECONDARY,
    "axes.labelcolor": INK, "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY, "font.size": 9, "legend.frameon": False,
})


def save_figure(fig, name, description):
    """Guardamos la figura en img/, la cerramos e imprimimos la traza."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG_DIR / f"{name}.png", dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print(f'Graph "{description}" saved to img/{name}.png')


def holm_correction(p_values):
    """Corrección de Holm-Bonferroni (controla FWER sin suponer independencia)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running_max)
    return adjusted


def spearman_ci(rho, n, level=0.95):
    """IC de Spearman por Fisher z con el error de Bonett y Wright (2000): sqrt((1 + rho²/2) / (n - 3))."""
    z = np.arctanh(rho)
    se = np.sqrt((1 + rho ** 2 / 2) / (n - 3))
    q = stats.norm.ppf(0.5 + level / 2)
    return np.tanh(z - q * se), np.tanh(z + q * se)


def encode_design(df):
    """Diseño de 39 columnas como el de la memoria de referencia: binarias 0/1 y nominales one-hot sin el primer nivel."""
    # Repetimos los pasos fijos de clean_deterministic (binarias 0/1, sin G1/G2) sin su traza de duplicados.
    cleaned = encoded(df).drop(columns=LEAKY, errors="ignore")
    return student_cleanup.StudentPreprocessor().fit_transform(cleaned).drop(columns=TARGET)


def encoded(df):
    """Copia con las 13 binarias en 0/1 (mapas fijos de cleanup.py)."""
    out = df.copy()
    for col, mapping in BINARY_MAPS.items():
        out[col] = out[col].map(mapping)
    return out


def development_rows(df):
    """Filas de train y val de la partición de cleanup.py: los ajustes y puntuaciones del análisis no tocan TEST."""
    # La partición solo depende del índice y de G3, que son los mismos en el crudo y en el limpio (0 duplicados).
    _, _, test = student_cleanup.split_train_val_test(df)
    return df.drop(index=test.index)


# ============================================================================
# PARTE 1: ANÁLISIS
# ============================================================================

def load_for_analysis():
    # === 1. Carga, procedencia y comprobación contra OpenML 44967 ===
    section("1. Carga, procedencia y comprobación contra OpenML 44967")
    # load_raw (cleanup.py) para con raise si cambian la forma, las columnas o alguna huella.
    df = student_cleanup.load_raw()
    print(f"Fichero: datasets/student_performance_por.csv; SHA-256: {hashlib.sha256(RAW_PATH.read_bytes()).hexdigest()}")
    print(f"Forma: {df.shape} (esperada {EXPECTED_SHAPE}); SHA-256 del DataFrame: {frame_sha256(df)}")
    # Comparamos con OpenML 44967 (caché por defecto de scikit-learn); fetch_openml omite G1 y G2 (ignore_attribute).
    openml = fetch_openml(data_id=OPENML_ID, as_frame=True, parser="liac-arff")
    details = openml.details
    print(f"OpenML id={OPENML_ID}, nombre={details.get('name')}, versión={details.get('version')}, "
          f"objetivo por defecto={details.get('default_target_attribute')}, "
          f"ignore_attribute={details.get('ignore_attribute')}, forma={openml.frame.shape}")
    reference = openml.frame
    common = [c for c in COLUMNS if c in reference.columns]
    same = all((reference[c].astype(str).to_numpy() == df[c].astype(str).to_numpy()).all() if df[c].dtype == object
               else np.array_equal(reference[c].astype(float).to_numpy(), df[c].astype(float).to_numpy())
               for c in common)
    print(f"Columnas comparadas: {len(common)}; iguales valor a valor: {same}")
    if not same:
        raise ValueError("student_performance_por.csv no coincide con OpenML 44967")
    # UCI student-por.csv tiene 649 filas y 33 atributos (Cortez y Silva, 2008); las dos fuentes coinciden en forma.
    print("UCI 320 (student-por.csv): 649 filas, 33 atributos, separador ';'; aquí: misma forma y nombres")
    print(df.head().to_string())
    return df


def analyse_schema(df):
    # === 2. Esquema, semántica y escalas ===
    section("2. Esquema, semántica y escalas")
    kind = {c: "binaria" for c in BINARY} | {c: "nominal" for c in NOMINAL} | \
           {c: "ordinal" for c in ORDINAL} | {c: "conteo" for c in COUNT} | {c: "nota 0-20" for c in LEAKY + [TARGET]}
    summary = pd.DataFrame({
        "tipo": [kind[c] for c in df.columns],
        "distintos": df.nunique(),
        "valores": [sorted(df[c].unique().tolist()) if df[c].nunique() <= 6 else f"{df[c].min()}-{df[c].max()}"
                    for c in df.columns],
        "significado": [LABELS[c] for c in df.columns],
    })
    print(summary.to_string())
    counts = pd.Series(kind).value_counts().to_dict()
    print(f"Tipos: {counts}")
    for col in NOMINAL:
        print(f"{col}: {df[col].value_counts().to_dict()}")
    print(f"failures: {df['failures'].value_counts().sort_index().to_dict()} (UCI: n si 1 <= n < 3, si no 4; "
          "aquí el máximo es 3)")
    print(f"Medu=0: {int((df['Medu'] == 0).sum())}, Fedu=0: {int((df['Fedu'] == 0).sum())} (0 = sin estudios)")
    n_bin, n_nom = len(BINARY), sum(len(v) - 1 for v in NOMINAL_LEVELS.values())
    print(f"Diseño esperado: {n_bin} binarias + {len(NUMERIC)} numéricas + {n_nom} indicadores (drop-first) = "
          f"{n_bin + len(NUMERIC) + n_nom}; sin drop-first {n_bin + len(NUMERIC) + n_nom + len(NOMINAL)}; "
          f"con G1/G2 {n_bin + len(NUMERIC) + n_nom + 2}")
    return summary


def analyse_duplicates_missing(df):
    # === 3. Ausentes y duplicados ===
    section("3. Ausentes y duplicados")
    features = [c for c in df.columns if c not in LEAKY + [TARGET]]
    print(f"Ausentes totales: {int(df.isna().sum().sum())}")
    print(f"Duplicados exactos (33 columnas): {int(df.duplicated().sum())}; sin G1/G2: "
          f"{int(df.drop(columns=LEAKY).duplicated().sum())}; solo las 30 variables: "
          f"{int(df[features].duplicated().sum())}")
    if df.isna().any().any():
        raise ValueError("Aparecen ausentes: el fichero ya no es el original")


def analyse_target(df):
    # === 4. Distribución del objetivo G3 y los ceros ===
    section("4. Distribución del objetivo G3 y los ceros")
    y = df[TARGET]
    print(y.describe().round(3).to_string())
    print(f"Asimetría: {stats.skew(y):.3f}; curtosis (exceso): {stats.kurtosis(y):.3f}; "
          f"valores distintos: {y.nunique()}")
    print(f"Frecuencias: {y.value_counts().sort_index().to_dict()}")
    zeros = df[y == 0]
    print(f"G3 = 0: {len(zeros)} filas ({100 * len(zeros) / len(df):.1f} %); siguiente nota: {y[y > 0].min()}; "
          f"filas con G3 en 1-5: {int(((y >= 1) & (y <= 5)).sum())}")
    print(f"  En G3 = 0: absences = 0 en {int((zeros['absences'] == 0).sum())} de {len(zeros)}; "
          f"G2 = 0 en {int((zeros['G2'] == 0).sum())}; G1 medio {zeros['G1'].mean():.1f}; "
          f"school=MS en {int((zeros['school'] == 'MS').sum())}; failures >= 1 en {int((zeros['failures'] >= 1).sum())}")
    print(f"  Resto: absences = 0 en {100 * (df[y > 0]['absences'] == 0).mean():.1f} %; "
          f"school=MS en {100 * (df[y > 0]['school'] == 'MS').mean():.1f} %; "
          f"failures >= 1 en {100 * (df[y > 0]['failures'] >= 1).mean():.1f} %")
    # Las faltas = 0 con nota 0 sugieren alumnos que dejaron el curso o no se presentaron (INFERIDO, UCI no lo dice).
    ms = df["school"] == "MS"
    print(f"  Tasa de G3 = 0 por escuela: GP {100 * (y[~ms] == 0).mean():.2f} %, MS {100 * (y[ms] == 0).mean():.2f} %")
    # Cuánto pesan los ceros en el error cuadrático alrededor de la media (descriptivo, sin modelo).
    sq = (y - y.mean()) ** 2
    print(f"  Error alrededor de la media (descriptivo): raíz del error cuadrático {np.sqrt(sq.mean()):.3f}; sin ceros {y[y > 0].std(ddof=0):.3f}; "
          f"los ceros son el {100 * len(zeros) / len(y):.1f} % de las filas y el {100 * sq[y == 0].sum() / sq.sum():.1f} "
          "% del error cuadrático")
    print(f"  Sin ceros: media {y[y > 0].mean():.2f}, asimetría {stats.skew(y[y > 0]):.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    counts = y.value_counts().reindex(range(0, 21), fill_value=0)
    ax.bar(counts.index, counts.values, color=[ACCENT_2 if v == 0 else ACCENT for v in counts.index], width=0.85)
    ax.axvline(y.mean(), color=ACCENT_3, linewidth=1, label=f"Media {y.mean():.2f}")
    ax.axvline(y.median(), color=INK_SECONDARY, linestyle=":", linewidth=1, label=f"Mediana {y.median():.0f}")
    ax.annotate(f"G3 = 0: {len(zeros)} filas\n({int((zeros['school'] == 'MS').sum())} de MS, "
                f"{int((zeros['absences'] == 0).sum())} con 0 faltas)", xy=(0, len(zeros)), xytext=(1.5, 70),
                fontsize=7.5, arrowprops={"arrowstyle": "->", "color": INK_SECONDARY})
    ax.set_xticks(range(0, 21, 2))
    ax.set_xlabel(LABELS[TARGET])
    ax.set_ylabel("Número de alumnos")
    ax.set_title("Distribución de la nota final G3")
    ax.legend(fontsize=7, loc="upper right")
    ax = axes[1]
    ax.scatter(df["G2"] + np.random.default_rng(SEED).uniform(-0.25, 0.25, len(df)), y, s=6, alpha=0.4,
               color=ACCENT, edgecolor="none")
    ax.scatter(zeros["G2"], zeros[TARGET], s=14, color=ACCENT_2, edgecolor="none", label="G3 = 0")
    ax.plot([0, 20], [0, 20], color=INK_SECONDARY, linestyle="--", linewidth=0.8, label="G3 = G2")
    ax.set_xlabel(f"{LABELS['G2']} (con ruido ±0.25)")
    ax.set_ylabel(LABELS[TARGET])
    ax.set_title(f"G3 frente a G2: r = {df[['G2', 'G3']].corr().iloc[0, 1]:.2f}")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    save_figure(fig, "target_distribution", "G3 distribution with the G3 = 0 cases and G3 against G2")


def analyse_leakage(df):
    # === 5. G1 y G2: información casi idéntica al objetivo ===
    section("5. G1 y G2: información casi idéntica al objetivo")
    corr = df[["G1", "G2", TARGET]].corr()
    spear = df[["G1", "G2", TARGET]].corr(method="spearman")
    print(f"Pearson: G1-G3 {corr.loc['G1', 'G3']:.3f}, G2-G3 {corr.loc['G2', 'G3']:.3f}, G1-G2 {corr.loc['G1', 'G2']:.3f}; "
          f"Spearman G2-G3 {spear.loc['G2', 'G3']:.3f}")
    print(f"|G3 - G2| <= 1 en el {100 * ((df[TARGET] - df['G2']).abs() <= 1).mean():.1f} % de las filas")
    # Comparamos por validación cruzada (5 pliegues) una regresión lineal con y sin G1/G2 sobre las 39 variables.
    # Solo usamos las filas de train y val: TEST queda apartado.
    df = development_rows(df)
    print(f"Validación cruzada sobre {len(df)} filas (train + val, semilla {SEED})")
    design = encode_design(df)
    y = df[TARGET].to_numpy(dtype=float)
    cv = KFold(5, shuffle=True, random_state=SEED)
    results = {}
    for label, X in [("39 variables", design), ("39 + G1 + G2", design.assign(G1=df["G1"], G2=df["G2"])),
                     ("solo G2", df[["G2"]]), ("solo G1", df[["G1"]])]:
        pred = cross_val_predict(LinearRegression(), X, y, cv=cv)
        results[label] = student_cleanup.regression_metrics(y, pred)
    for label, m in results.items():
        print(f"  CV 5 pliegues, regresión lineal ({label}): {m}")
    # Cortez y Silva (2008) separan tres escenarios: A (con G1 y G2), B (solo G1) y C (sin notas previas).
    print("La memoria de referencia (39 variables, RMSE 2.26) está lejos del régimen con G1/G2 (~1.3): encaja con el escenario C (INFERIDO)")
    return results


def analyse_univariate(df):
    # === 6. Estadística univariante ===
    section("6. Estadística univariante")
    rows = []
    for col in NUMERIC:
        x = df[col]
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        rows.append({"variable": col, "media": x.mean(), "mediana": x.median(), "desv": x.std(),
                     "min": x.min(), "max": x.max(), "distintos": x.nunique(),
                     "moda_%": 100 * x.value_counts(normalize=True).iloc[0],
                     "asimetría": stats.skew(x), "curtosis": stats.kurtosis(x),
                     "atípicos_IQR": int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum()) if iqr > 0 else np.nan,
                     "asim_log1p": stats.skew(np.log1p(x))})
    table = pd.DataFrame(rows).set_index("variable")
    with pd.option_context("display.float_format", "{:.3g}".format):
        print(table.to_string())
    print(f"|asimetría| > 1: {table.index[table['asimetría'].abs() > 1].tolist()}")
    a = df["absences"]
    print(f"absences: ceros {100 * (a == 0).mean():.1f} %, p90 {a.quantile(0.9):.0f}, p99 {a.quantile(0.99):.0f}, "
          f"máximo {a.max()}; pares {100 * (a[a > 0] % 2 == 0).mean():.0f} % de los no nulos")
    print(f"failures: {100 * (df['failures'] == 0).mean():.1f} % con 0")
    binary_rates = {c: round(float(encoded(df)[c].mean()), 3) for c in BINARY}
    print(f"Proporción de 1 en las binarias: {binary_rates}")
    print(f"Binarias con < 15 % en un nivel: {[c for c, p in binary_rates.items() if min(p, 1 - p) < 0.15]}")

    fig, axes = plt.subplots(3, 5, figsize=(14, 7.5))
    for ax, col in zip(axes.ravel(), NUMERIC):
        counts = df[col].value_counts().sort_index()
        ax.bar(counts.index, counts.values, color=ACCENT, width=0.8 if col != "absences" else 0.9)
        ax.set_title(col, fontsize=9)
        ax.text(0.97, 0.93, f"asim. {stats.skew(df[col]):.2f}", transform=ax.transAxes, ha="right", va="top",
                fontsize=7, color=INK_SECONDARY)
        ax.set_xlabel(LABELS[col], fontsize=7)
        ax.set_ylabel("Alumnos", fontsize=7)
    ax = axes.ravel()[len(NUMERIC)]
    rates = pd.Series(binary_rates).sort_values()
    ax.barh(rates.index, rates.values, color=ACCENT_3)
    ax.axvline(0.5, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
    ax.set_xlabel("Proporción de 1", fontsize=7)
    ax.set_title("Binarias (13)", fontsize=9)
    ax.tick_params(axis="y", labelsize=6.5)
    for ax in axes.ravel()[len(NUMERIC) + 1:]:
        ax.axis("off")
    fig.suptitle("Distribución de las 13 numéricas (escalas enteras) y proporción de 1 en las 13 binarias",
                 fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "feature_distributions", "Bar charts of numeric features and binary proportions")
    return table


def analyse_feature_target(df):
    # === 7. Relación de cada variable con G3 ===
    section("7. Relación de cada variable con G3")
    y = df[TARGET]
    n = len(df)
    enc = encoded(df)
    rows = []
    # Numéricas y ordinales: Spearman (monótona, robusta a empates y a la escala entera).
    for col in NUMERIC:
        res = stats.spearmanr(df[col], y)
        lo, hi = spearman_ci(res.statistic, n)
        rows.append({"variable": col, "tipo": "numérica", "prueba": "Spearman", "efecto": res.statistic,
                     "ic_lo": lo, "ic_hi": hi, "p": res.pvalue, "medida": "rho_s"})
    # Binarias: Mann-Whitney y correlación biserial de rangos r = 2U/(n1 n2) - 1 (positivo: el nivel 1 tiene más nota).
    for col in BINARY:
        one, zero = y[enc[col] == 1], y[enc[col] == 0]
        mw = stats.mannwhitneyu(one, zero, alternative="two-sided")
        r = 2 * mw.statistic / (len(one) * len(zero)) - 1
        rows.append({"variable": col, "tipo": "binaria", "prueba": "Mann-Whitney", "efecto": r, "ic_lo": np.nan,
                     "ic_hi": np.nan, "p": mw.pvalue, "medida": "r_biserial"})
    # Nominales: Kruskal-Wallis y épsilon² = H (n + 1) / (n² - 1).
    for col in NOMINAL:
        groups = [y[df[col] == lv] for lv in NOMINAL_LEVELS[col]]
        kw = stats.kruskal(*groups)
        rows.append({"variable": col, "tipo": "nominal", "prueba": "Kruskal-Wallis",
                     "efecto": kw.statistic * (n + 1) / (n ** 2 - 1), "ic_lo": np.nan, "ic_hi": np.nan,
                     "p": kw.pvalue, "medida": "epsilon2"})
    table = pd.DataFrame(rows).set_index("variable")
    # Corregimos por Holm porque hacemos 30 contrastes a la vez.
    table["p_holm"] = holm_correction(table["p"])
    table["abs"] = table["efecto"].abs()
    table = table.sort_values(["tipo", "abs"], ascending=[True, False])
    with pd.option_context("display.float_format", "{:.3g}".format):
        print(table.drop(columns="abs").to_string())
    print(f"Significativas tras Holm (p < 0.05): {table.index[table['p_holm'] < 0.05].tolist()}")
    for col in NOMINAL + ["failures", "higher", "school"]:
        print(f"  {col}: mediana de G3 por nivel {df.groupby(col)[TARGET].median().to_dict()}")
    # Sin los ceros comprobamos si el efecto de school se debe a los 14 ceros de MS.
    pos = y > 0
    for col in ["school", "higher", "failures"]:
        x = enc.loc[pos, col]
        if col in BINARY:
            one, zero = y[pos][x == 1], y[pos][x == 0]
            r = 2 * stats.mannwhitneyu(one, zero).statistic / (len(one) * len(zero)) - 1
            print(f"  {col} sin G3 = 0: r biserial {r:.3f} (con ceros {table.loc[col, 'efecto']:.3f})")
        else:
            print(f"  {col} sin G3 = 0: rho_s {stats.spearmanr(x, y[pos]).statistic:.3f} "
                  f"(con ceros {table.loc[col, 'efecto']:.3f})")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    sub = table[table["tipo"] != "nominal"].sort_values("efecto")
    colors = [ACCENT if t == "numérica" else ACCENT_3 for t in sub["tipo"]]
    for i, (val, p) in enumerate(zip(sub["efecto"], sub["p_holm"])):
        ax.barh(i, val, color=colors[i], alpha=1.0 if p < 0.05 else 0.3)
    ax.set_yticks(range(len(sub)), [f"{v} ({'ρ' if t == 'numérica' else 'r'})" for v, t in zip(sub.index, sub["tipo"])],
                  fontsize=7)
    ax.axvline(0, color=INK_SECONDARY, linewidth=0.8)
    ax.set_xlabel("Tamaño del efecto con G3 (ρ de Spearman o r biserial de rangos)")
    ax.set_title("Asociación con G3 (opaco: p de Holm < 0.05)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ACCENT), plt.Rectangle((0, 0), 1, 1, color=ACCENT_3)],
              labels=["Numérica u ordinal", "Binaria (1 frente a 0)"], fontsize=7, loc="lower right")
    ax = axes[1]
    panels = ["failures", "higher", "school", "Mjob"]
    positions, data, ticks, k = [], [], [], 0
    for col in panels:
        levels = NOMINAL_LEVELS[col] if col in NOMINAL else sorted(df[col].unique())
        for lv in levels:
            data.append(y[df[col] == lv].to_numpy())
            positions.append(k)
            ticks.append(f"{col}={lv}\nn={int((df[col] == lv).sum())}")
            k += 1
        k += 0.8
    ax.boxplot(data, positions=positions, widths=0.6, medianprops={"color": INK},
               flierprops={"markersize": 2.5, "markerfacecolor": ACCENT_2, "markeredgecolor": "none"})
    ax.set_xticks(positions, ticks, rotation=90, fontsize=6.5)
    ax.set_ylabel(LABELS[TARGET])
    ax.set_title("G3 por nivel en cuatro de las variables más asociadas")
    fig.tight_layout()
    save_figure(fig, "feature_target_effects", "Effect sizes of each feature with G3 and G3 by level")
    return table


def analyse_multicollinearity(df):
    # === 8. Multicolinealidad (correlaciones y VIF en el diseño de 39 columnas) ===
    section("8. Multicolinealidad")
    enc = encoded(df)
    cols = NUMERIC + BINARY
    spearman = enc[cols + [TARGET]].corr(method="spearman")
    pairs = [(a, b, spearman.loc[a, b]) for i, a in enumerate(cols) for b in cols[i + 1:]]
    pairs = pd.DataFrame(pairs, columns=["a", "b", "spearman"])
    print("Pares con mayor |Spearman| (numéricas y binarias):")
    print(pairs.reindex(pairs["spearman"].abs().sort_values(ascending=False).index).head(10).round(3).to_string(index=False))
    print(f"Medu-Fedu: iguales en el {100 * (df['Medu'] == df['Fedu']).mean():.1f} % de las filas; "
          f"Dalc <= Walc en el {100 * (df['Dalc'] <= df['Walc']).mean():.1f} %")
    # V de Cramér entre nominales y con las variables que esperamos relacionadas (Mjob-Medu, guardian-age).
    def cramers_v(a, b):
        table = pd.crosstab(a, b)
        chi2 = stats.chi2_contingency(table, correction=False)[0]
        return np.sqrt(chi2 / (len(a) * (min(table.shape) - 1)))
    for a, b in [("Mjob", "Fjob"), ("Mjob", "Medu"), ("Fjob", "Fedu"), ("guardian", "age"), ("school", "address"),
                 ("school", "reason")]:
        print(f"  V de Cramér {a}-{b}: {cramers_v(df[a], df[b]):.3f}")

    def vif_table(X):
        Xc = sm.add_constant(X)
        return pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])], index=X.columns)

    design = encode_design(df)
    vif = vif_table(design)
    print(f"VIF en el diseño de {design.shape[1]} columnas (mayores):")
    print(vif.sort_values(ascending=False).head(12).round(2).to_string())
    print(f"VIF > 5: {vif.index[vif > 5].tolist()}; > 10: {vif.index[vif > 10].tolist()}; máximo {vif.max():.2f}")
    std = (design - design.mean()) / design.std()
    print(f"Número de condición del diseño estandarizado: {np.linalg.cond(std.values):.1f}")
    belsley = sm.add_constant(design).to_numpy()
    belsley = belsley / np.linalg.norm(belsley, axis=0)
    sv = np.linalg.svd(belsley, compute_uv=False)
    print(f"Número de condición de Belsley (con constante, sin centrar): {sv[0] / sv[-1]:.1f}")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    labels = cols + [TARGET]
    im = ax.imshow(spearman.values, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j and abs(spearman.values[i, j]) >= 0.25:
                ax.text(j, i, f"{spearman.values[i, j]:.2f}", ha="center", va="center", fontsize=4.8,
                        color="white" if abs(spearman.values[i, j]) > 0.6 else INK)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(labels)), labels, fontsize=6.5)
    ax.grid(False)
    ax.set_title("Correlación de Spearman (cifras si |ρ| ≥ 0.25)")
    fig.colorbar(im, ax=ax, shrink=0.75, label="ρ de Spearman")
    ax = axes[1]
    ordered = vif.sort_values()
    ax.barh(ordered.index, ordered.values, color=[ACCENT_2 if v > 5 else ACCENT for v in ordered])
    ax.axvline(5, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
    ax.set_xlabel("VIF")
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_title(f"VIF en el diseño de {design.shape[1]} columnas (línea: 5)")
    fig.tight_layout()
    save_figure(fig, "correlation_vif", "Spearman correlation heatmap and VIF of the 39-column design")
    return vif, spearman


def analyse_residuals(df):
    # === 9. Heterocedasticidad y residuos de un modelo lineal (solo diagnóstico) ===
    section("9. Heterocedasticidad y residuos de un modelo lineal (diagnóstico)")
    # Ajustamos MCO con el diseño de 39 columnas en train + val: es un diagnóstico y TEST queda apartado.
    df = development_rows(df)
    X = sm.add_constant(encode_design(df))
    y = df[TARGET].astype(float)
    model = sm.OLS(y, X).fit()
    resid, fitted = model.resid, model.fittedvalues
    print(f"MCO en las {len(df)} filas de train + val: R²={model.rsquared:.3f}, R² ajustado={model.rsquared_adj:.3f}, "
          f"RMSE en entrenamiento={np.sqrt(np.mean(resid ** 2)):.3f}")
    bp = het_breuschpagan(resid, X)
    print(f"Breusch-Pagan (Koenker): LM={bp[0]:.1f}, gl={X.shape[1] - 1}, p={bp[1]:.2e}")
    print(f"Residuos: asimetría {stats.skew(resid):.3f}, curtosis {stats.kurtosis(resid):.3f}, "
          f"Jarque-Bera p={stats.jarque_bera(resid).pvalue:.2e}")
    zero = y == 0
    print(f"Residuo medio en G3 = 0: {resid[zero].mean():.2f} (n={int(zero.sum())}); en el resto {resid[~zero].mean():.2f}")
    print(f"Los ceros aportan el {100 * (resid[zero] ** 2).sum() / (resid ** 2).sum():.1f} % de la suma de cuadrados residual")
    # Repetimos sin los ceros para ver si la heterocedasticidad y la cola izquierda vienen de ellos.
    m2 = sm.OLS(y[~zero], X[~zero]).fit()
    bp2 = het_breuschpagan(m2.resid, X[~zero])
    print(f"Sin G3 = 0: R²={m2.rsquared:.3f}, RMSE={np.sqrt(np.mean(m2.resid ** 2)):.3f}, Breusch-Pagan p={bp2[1]:.2e}, "
          f"asimetría residuos {stats.skew(m2.resid):.3f}, curtosis {stats.kurtosis(m2.resid):.3f}")
    tertiles = pd.qcut(fitted, 3, labels=["bajo", "medio", "alto"])
    print(f"Desviación de residuos por tercio de predicción: {resid.groupby(tertiles, observed=True).std().round(2).to_dict()}")
    print(f"Predicciones fuera de [0, 20]: {int(((fitted < 0) | (fitted > 20)).sum())}; rango {fitted.min():.1f}-{fitted.max():.1f}")
    coefs = model.params.drop("const")
    top = coefs[model.pvalues.drop("const") < 0.05].sort_values(key=np.abs, ascending=False)
    print(f"Coeficientes MCO con p < 0.05 (sin corregir): {top.round(3).to_dict()}")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    ax.scatter(fitted[~zero], resid[~zero], s=7, alpha=0.5, color=ACCENT, edgecolor="none")
    ax.scatter(fitted[zero], resid[zero], s=12, alpha=0.9, color=ACCENT_2, edgecolor="none", label="G3 = 0")
    smooth = lowess(resid, fitted, frac=0.4)
    ax.plot(smooth[:, 0], smooth[:, 1], color=INK, linewidth=1.3, label="LOWESS")
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    ax.set_xlabel("Valor ajustado (nota)")
    ax.set_ylabel("Residuo (nota)")
    ax.set_title("Residuos frente a ajustados")
    ax.legend(fontsize=7)
    ax = axes[1]
    scale = np.sqrt(np.abs(resid / resid.std()))
    ax.scatter(fitted, scale, s=7, alpha=0.5, color=ACCENT, edgecolor="none")
    smooth = lowess(scale, fitted, frac=0.4)
    ax.plot(smooth[:, 0], smooth[:, 1], color=INK, linewidth=1.3)
    ax.set_xlabel("Valor ajustado (nota)")
    ax.set_ylabel("√|residuo estandarizado|")
    ax.set_title(f"Escala-localización (Breusch-Pagan p = {bp[1]:.1e})")
    ax = axes[2]
    stats.probplot(resid, dist="norm", plot=ax)
    ax.get_lines()[0].set(markersize=3, color=ACCENT, alpha=0.7)
    ax.get_lines()[1].set(color=ACCENT_2)
    ax.set_title("Q-Q normal de los residuos")
    ax.set_xlabel("Cuantiles teóricos")
    ax.set_ylabel("Cuantiles observados")
    fig.tight_layout()
    save_figure(fig, "residual_diagnostics", "Residual diagnostics of a linear baseline")


def summarise_for_tinto_xai(df, spearman):
    # === 10. Implicaciones para TINTO y XAI ===
    section("10. Implicaciones para TINTO y XAI")
    design = encode_design(df)
    distinct = design.nunique()
    print(f"Diseño: {design.shape[1]} columnas; con 2 valores: {int((distinct == 2).sum())}; con 3-6: "
          f"{int(((distinct > 2) & (distinct <= 6)).sum())}; con más de 6: {distinct[distinct > 6].to_dict()}")
    # Ilustramos el min-max en las 649 filas; en el pipeline real TINTOlib lo ajusta solo en TRAIN.
    scaled = (design - design.min()) / (design.max() - design.min())
    print(f"Intensidades de píxel distintas por columna tras min-max: mediana {int(scaled.nunique().median())}; "
          f"celdas exactamente 0 o 1: {100 * scaled.isin([0, 1]).to_numpy().mean():.1f} %")
    a = scaled["absences"]
    print(f"absences tras min-max: mediana {a.median():.3f}, {100 * (a < 0.1).mean():.1f} % por debajo de 0.1 "
          f"(con log1p: mediana {np.log1p(df['absences']).median() / np.log1p(df['absences']).max():.3f})")
    cols = NUMERIC + BINARY
    strong = [(a, b, round(float(spearman.loc[a, b]), 2)) for i, a in enumerate(cols) for b in cols[i + 1:]
              if abs(spearman.loc[a, b]) >= 0.4]
    print(f"Pares con |ρ_s| >= 0.4 (atribuciones que pueden repartirse): {strong}")
    print("Grupos one-hot (los indicadores de una nominal deben sumarse al explicar): "
          f"{ {c: [f'{c}_{lv}' for lv in NOMINAL_LEVELS[c][1:]] for c in NOMINAL} }")
    print(f"Base implícita del drop-first: Mjob=at_home, Fjob=at_home, reason=course, guardian=father "
          f"({ {c: int((df[c] == NOMINAL_LEVELS[c][0]).sum()) for c in NOMINAL} } filas)")


def run_analysis():
    df = load_for_analysis()
    analyse_schema(df)
    analyse_duplicates_missing(df)
    analyse_target(df)
    analyse_leakage(df)
    analyse_univariate(df)
    analyse_feature_target(df)
    _, spearman = analyse_multicollinearity(df)
    analyse_residuals(df)
    summarise_for_tinto_xai(df, spearman)


if __name__ == "__main__":
    run_analysis()
    # PARTE 2: LIMPIEZA, importada de cleanup.py (autocontenida: no usa ningún estado del análisis).
    run_cleanup()
