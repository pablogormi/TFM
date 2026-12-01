"""Análisis exploratorio del dataset Boston Housing (Harrison y Rubinfeld, 1978; regresión) seguido de su limpieza.

Ejecución: python boston_analysis.py (desde cualquier carpeta); genera las figuras en img/ y, con cleanup.py, escribe boston_cleaned.csv.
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
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

# La limpieza vive solo en cleanup.py: la cargamos por ruta (sin tocar sys.path) y sin escribir __pycache__.
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("boston_cleanup", Path(__file__).resolve().parent / "cleanup.py")
boston_cleanup = importlib.util.module_from_spec(_spec)
sys.modules["boston_cleanup"] = boston_cleanup
_spec.loader.exec_module(boston_cleanup)
run_cleanup, section, frame_sha256 = boston_cleanup.run_cleanup, boston_cleanup.section, boston_cleanup.frame_sha256

SEED = boston_cleanup.SEED
SCRIPT_DIR = Path(__file__).resolve().parent
IMG_DIR = SCRIPT_DIR / "img"
DPI = 200

# Columnas, objetivo, niveles de RAD y huellas fijadas los define cleanup.py: una sola fuente para ambos.
COLUMNS, TARGET, FEATURES = boston_cleanup.COLUMNS, boston_cleanup.TARGET, boston_cleanup.FEATURES
RAW_PATH, RAD_LEVELS, EXPECTED_SHAPE = boston_cleanup.RAW_PATH, boston_cleanup.RAD_LEVELS, boston_cleanup.EXPECTED_SHAPE
# CHAS es binaria y RAD un índice discreto de accesibilidad; el resto son continuas o casi continuas.
BINARY = ["CHAS"]
ORDINAL = ["RAD"]
CONTINUOUS = [c for c in FEATURES if c not in BINARY + ORDINAL]
CENSOR_VALUE = 50.0
OPENML_ID = 531

# Descripciones de StatLib (boston.names) para las etiquetas de las figuras.
LABELS = {
    "CRIM": "CRIM (criminalidad per cápita)",
    "ZN": "ZN (% suelo residencial > 25 000 ft²)",
    "INDUS": "INDUS (% suelo industrial)",
    "CHAS": "CHAS (linda con el río Charles)",
    "NOX": "NOX (óxidos de nitrógeno, pp10M)",
    "RM": "RM (habitaciones por vivienda)",
    "AGE": "AGE (% viviendas anteriores a 1940)",
    "DIS": "DIS (distancia a centros de empleo)",
    "RAD": "RAD (accesibilidad a autopistas)",
    "TAX": "TAX (impuesto por 10 000 $)",
    "PTRATIO": "PTRATIO (alumnos por profesor)",
    "B": "B = 1000(Bk − 0.63)²",
    "LSTAT": "LSTAT (% población de estatus bajo)",
    "MEDV": "MEDV (valor mediano, miles de $)",
}

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
ACCENT = "#2a78d6"
ACCENT_2 = "#eb6834"
ACCENT_3 = "#159f7c"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": INK_SECONDARY,
    "axes.labelcolor": INK,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "font.size": 9,
    "legend.frameon": False,
})


def save_figure(fig, name, description):
    """Guardamos la figura en img/, la cerramos e imprimimos la traza."""
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG_DIR / f"{name}.png", dpi=DPI, bbox_inches="tight")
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
    """Diseño de 20 columnas como el de la memoria de referencia: RAD one-hot sin RAD_1, sin log1p."""
    return boston_cleanup.BostonPreprocessor(log_columns=[]).fit_transform(df[FEATURES])


# ============================================================================
# PARTE 1: ANÁLISIS
# ============================================================================

def load_for_analysis():
    # === 1. Carga, procedencia y comprobación contra OpenML 531 ===
    section("1. Carga, procedencia y comprobación contra OpenML 531")
    # load_raw (cleanup.py) lee el formato de StatLib y para con raise si cambian la forma o alguna huella.
    df = boston_cleanup.load_raw()
    file_digest = hashlib.sha256(RAW_PATH.read_bytes()).hexdigest()
    print(f"Fichero: datasets/housing.csv; SHA-256 del fichero: {file_digest}")
    print(f"Forma: {df.shape} (esperada {EXPECTED_SHAPE}); SHA-256 del DataFrame: {frame_sha256(df)}")

    # Comparamos valor a valor con OpenML 531 (misma tabla que StatLib); usa la caché por defecto de scikit-learn.
    openml = fetch_openml(data_id=OPENML_ID, as_frame=True)
    reference = openml.frame.copy()
    print(f"OpenML id={OPENML_ID}, nombre={openml.details.get('name')}, versión={openml.details.get('version')}, "
          f"forma={reference.shape}")
    if list(reference.columns) != COLUMNS or reference.shape != df.shape:
        raise ValueError("OpenML 531 no tiene las mismas columnas o forma que housing.csv")
    # OpenML declara CHAS y RAD como nominales (texto); los pasamos a número para comparar.
    reference = reference.apply(lambda s: pd.to_numeric(s.astype(str)))
    diff = (df - reference).abs()
    exact = (df.to_numpy() == reference.to_numpy())
    print(f"Celdas idénticas: {int(exact.sum())} de {exact.size}; máx. |diferencia| por columna: "
          f"{ {c: float(v) for c, v in diff.max().items() if v > 0} or 'ninguna'}")
    same = np.allclose(df.to_numpy(), reference.to_numpy(), rtol=0, atol=1e-9)
    print(f"np.allclose(housing.csv, OpenML 531, atol=1e-9): {same}")
    if not same:
        raise ValueError("housing.csv no coincide con OpenML 531")
    print("Primeras filas:")
    print(df.head().to_string())
    return df


def analyse_schema(df):
    # === 2. Esquema y tipos ===
    section("2. Esquema y tipos")
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "distintos": df.nunique(),
        "min": df.min(),
        "max": df.max(),
        "enteros": [bool(np.all(np.isclose(df[c], df[c].round()))) for c in df.columns],
        "ceros_%": (100 * (df == 0).mean()).round(1),
    })
    print(summary.to_string())
    print(f"CHAS: {df['CHAS'].value_counts().sort_index().to_dict()} (binaria 0/1)")
    rad_counts = df["RAD"].value_counts().sort_index().to_dict()
    print(f"RAD: {rad_counts}; niveles documentados {RAD_LEVELS}")
    if set(df["CHAS"]) != {0, 1} or set(df["RAD"]) != set(RAD_LEVELS):
        raise ValueError("CHAS o RAD tienen niveles fuera de los documentados")
    print(f"ZN: {int((df['ZN'] == 0).sum())} ceros ({100 * (df['ZN'] == 0).mean():.1f} %), "
          f"{df['ZN'].nunique()} valores distintos")
    tax_top = df["TAX"].value_counts().head(3).to_dict()
    print(f"TAX: {df['TAX'].nunique()} valores distintos; los más frecuentes {tax_top}")
    print(f"PTRATIO=20.2 en {int((df['PTRATIO'] == 20.2).sum())} filas; INDUS=18.1 en {int((df['INDUS'] == 18.1).sum())}")
    # B = 1000(Bk - 0.63)^2 con Bk = proporción de residentes negros del municipio (boston.names).
    b_max = 1000 * 0.63 ** 2
    b_one = 1000 * (1 - 0.63) ** 2
    print(f"B: tope teórico {b_max:.1f} (Bk = 0); filas en el tope: {int(np.isclose(df['B'], b_max).sum())}")
    # Con Bk en [0, 1], B >= 136.9 solo admite la raíz Bk = 0.63 - sqrt(B/1000); por debajo hay dos raíces.
    ambiguous = int((df["B"] < b_one).sum())
    print(f"B < {b_one:.1f} (Bk ambiguo: dos raíces en [0, 1]): {ambiguous} filas; resto invertible")
    return summary


def analyse_duplicates_missing(df):
    # === 3. Ausentes y duplicados ===
    section("3. Ausentes y duplicados")
    print(f"Ausentes totales: {int(df.isna().sum().sum())}")
    print(f"Filas duplicadas exactas: {int(df.duplicated().sum())}")
    print(f"Filas con las mismas 13 variables (con o sin igual objetivo): {int(df.duplicated(subset=FEATURES).sum())}")
    if df.isna().any().any():
        raise ValueError("Aparecen ausentes: el fichero ya no es el original")


def analyse_target(df):
    # === 4. Distribución del objetivo y censura en 50 ===
    section("4. Distribución del objetivo y censura en 50")
    y = df[TARGET]
    print(y.describe().round(3).to_string())
    print(f"Asimetría: {stats.skew(y):.3f}; curtosis (exceso): {stats.kurtosis(y):.3f}")
    n_censored = int((y == CENSOR_VALUE).sum())
    print(f"Filas con MEDV = {CENSOR_VALUE:.0f}: {n_censored} ({100 * n_censored / len(y):.1f} %); "
          f"siguiente valor: {y[y < CENSOR_VALUE].max()}")
    # Comparamos la masa en 50 con la que esperaríamos por la cola de los valores vecinos (45-49.9).
    print(f"Filas en [45, 50): {int(((y >= 45) & (y < 50)).sum())} frente a {n_censored} exactamente en 50")
    print(f"Shapiro-Wilk: p={stats.shapiro(y).pvalue:.2e}; con log(MEDV): asimetría {stats.skew(np.log(y)):.3f}")
    print(f"Sin las censuradas: media {y[y < 50].mean():.2f} frente a {y.mean():.2f}; "
          f"asimetría {stats.skew(y[y < 50]):.3f}")
    censored = df[y == CENSOR_VALUE]
    print("Perfil de las censuradas (mediana) frente al resto:")
    print(pd.DataFrame({"MEDV=50": censored[FEATURES].median(), "resto": df[y < 50][FEATURES].median()}).round(2).T.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.hist(y, bins=45, color=ACCENT, alpha=0.85, edgecolor="white", density=True)
    grid = np.linspace(y.min(), y.max(), 300)
    ax.plot(grid, stats.gaussian_kde(y)(grid), color=INK, linewidth=1.2, label="KDE")
    ax.axvline(CENSOR_VALUE, color=ACCENT_2, linestyle="--", linewidth=1, label=f"Censura en 50 ({n_censored} filas)")
    ax.axvline(y.mean(), color=ACCENT_3, linewidth=1, label=f"Media {y.mean():.1f}")
    ax.axvline(y.median(), color=INK_SECONDARY, linestyle=":", linewidth=1, label=f"Mediana {y.median():.1f}")
    ax.set_xlabel(LABELS[TARGET])
    ax.set_ylabel("Densidad")
    ax.set_title("Distribución de MEDV")
    ax.legend(fontsize=7)
    ax = axes[1]
    stats.probplot(y, dist="norm", plot=ax)
    ax.get_lines()[0].set(markersize=3, color=ACCENT, alpha=0.7)
    ax.get_lines()[1].set(color=ACCENT_2)
    ax.set_title("Gráfico Q-Q normal de MEDV")
    ax.set_xlabel("Cuantiles teóricos")
    ax.set_ylabel("Cuantiles observados")
    save_figure(fig, "target_distribution", "MEDV distribution and normal Q-Q plot")


def analyse_univariate(df):
    # === 5. Estadística univariante, normalidad y atípicos ===
    section("5. Estadística univariante, normalidad y atípicos")
    rows = []
    for col in CONTINUOUS + ORDINAL:
        x = df[col]
        q1, q3 = x.quantile([0.25, 0.75])
        iqr = q3 - q1
        # Tukey (1.5 IQR) no supone normalidad; con IQR = 0 marcaría todo valor distinto de la mediana, así que lo saltamos.
        tukey = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum()) if iqr > 0 else np.nan
        # La z robusta (mediana y MAD, umbral 3.5 de Iglewicz y Hoaglin) es estable ante las colas largas.
        mad = stats.median_abs_deviation(x, scale="normal")
        # En RAD (índice con 9 niveles) no tiene sentido hablar de atípicos: dejamos NaN.
        robust = int((np.abs(x - x.median()) / mad > 3.5).sum()) if mad > 0 and col not in ORDINAL else np.nan
        tukey = np.nan if col in ORDINAL else tukey
        rows.append({
            "variable": col, "media": x.mean(), "mediana": x.median(), "desv": x.std(),
            "asimetría": stats.skew(x), "curtosis": stats.kurtosis(x),
            "Shapiro_p": stats.shapiro(x).pvalue, "atípicos_IQR": tukey, "atípicos_MAD": robust,
            "asim_log1p": stats.skew(np.log1p(x)) if (x >= 0).all() else np.nan,
        })
    table = pd.DataFrame(rows).set_index("variable")
    with pd.option_context("display.float_format", "{:.3g}".format):
        print(table.to_string())
    print(f"Variables con |asimetría| > 1: {table.index[table['asimetría'].abs() > 1].tolist()}")
    print(f"Shapiro-Wilk rechaza normalidad (p < 0.05) en {int((table['Shapiro_p'] < 0.05).sum())} de {len(table)}")
    crim = df["CRIM"]
    print(f"CRIM: el 75 % está por debajo de {crim.quantile(0.75):.2f} y el máximo es {crim.max():.1f} "
          f"({crim.max() / crim.median():.0f} veces la mediana)")
    zn_fence = df["ZN"].quantile(0.75) + 1.5 * (df["ZN"].quantile(0.75) - df["ZN"].quantile(0.25))
    print(f"ZN: IQR = {df['ZN'].quantile(0.75) - df['ZN'].quantile(0.25):.1f}; de sus {int((df['ZN'] > 0).sum())} "
          f"valores no nulos, Tukey marca los {int((df['ZN'] > zn_fence).sum())} por encima de {zn_fence:.2f} "
          "(mezcla de cero y continua, no atípicos)")
    print(f"B: {int((df['B'] > 390).sum())} filas por encima de 390; la cola izquierda (<100) tiene "
          f"{int((df['B'] < 100).sum())} filas")

    cols = CONTINUOUS + ORDINAL + [TARGET]
    fig, axes = plt.subplots(3, 5, figsize=(14, 7.5))
    for ax, col in zip(axes.ravel(), cols):
        ax.hist(df[col], bins=30, color=ACCENT if col != TARGET else ACCENT_2, alpha=0.85, edgecolor="white")
        skew = stats.skew(df[col])
        ax.set_title(col, fontsize=9)
        ax.text(0.97, 0.93, f"asim. {skew:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=7,
                color=INK_SECONDARY)
        ax.set_xlabel(LABELS[col], fontsize=7)
        ax.set_ylabel("Frecuencia", fontsize=7)
    for ax in axes.ravel()[len(cols):]:
        ax.axis("off")
    fig.suptitle("Histogramas de las variables numéricas y del objetivo", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "feature_histograms", "Histograms of numeric features and target")

    # Normalizamos con mediana y MAD para poner todas las variables en la misma escala robusta.
    fig, ax = plt.subplots(figsize=(10, 4))
    robust_z = []
    for col in CONTINUOUS:
        mad = stats.median_abs_deviation(df[col], scale="normal")
        robust_z.append((df[col] - df[col].median()) / (mad if mad > 0 else df[col].std()))
    ax.boxplot(robust_z, widths=0.6, flierprops={"markersize": 2.5, "markerfacecolor": ACCENT_2,
                                                           "markeredgecolor": "none"},
               medianprops={"color": INK})
    ax.set_xticks(range(1, len(CONTINUOUS) + 1), CONTINUOUS)
    ax.axhline(3.5, color=ACCENT_2, linestyle="--", linewidth=0.8)
    ax.axhline(-3.5, color=ACCENT_2, linestyle="--", linewidth=0.8)
    ax.set_ylabel("z robusta: (x − mediana) / MAD")
    ax.set_title("Diagramas de caja en escala robusta (líneas: |z| = 3.5)")
    ax.text(0.01, 0.97, "ZN usa la desviación típica (MAD = 0)", transform=ax.transAxes, fontsize=7,
            va="top", color=INK_SECONDARY)
    save_figure(fig, "feature_boxplots_robust", "Robust-scaled boxplots of continuous features")
    return table


def analyse_feature_target(df):
    # === 6. Relación de cada variable con el objetivo (lineal y monótona) ===
    section("6. Relación de cada variable con el objetivo")
    y = df[TARGET]
    n = len(df)
    rows = []
    for col in CONTINUOUS + ORDINAL + BINARY:
        x = df[col]
        pearson = stats.pearsonr(x, y)
        p_ci = pearson.confidence_interval(0.95)
        spearman = stats.spearmanr(x, y)
        s_ci = spearman_ci(spearman.statistic, n)
        # Medimos la no linealidad con el término cuadrático: prueba F entre modelos anidados (lineal y cuadrático).
        m1 = sm.OLS(y, sm.add_constant(np.column_stack([x]))).fit()
        # En una binaria x² = x, así que el modelo cuadrático no existe y lo saltamos.
        m2 = None if col in BINARY else sm.OLS(y, sm.add_constant(np.column_stack([x, (x - x.mean()) ** 2]))).fit()
        f_p = np.nan if m2 is None else m2.compare_f_test(m1)[1]
        rows.append({"variable": col, "pearson": pearson.statistic, "p_lo": p_ci.low, "p_hi": p_ci.high,
                     "pearson_p": pearson.pvalue, "spearman": spearman.statistic, "s_lo": s_ci[0], "s_hi": s_ci[1],
                     "spearman_p": spearman.pvalue, "R2_lineal": m1.rsquared,
                     "R2_cuadr": np.nan if m2 is None else m2.rsquared, "p_cuadr": f_p})
    table = pd.DataFrame(rows).set_index("variable")
    # Corregimos por Holm porque hacemos 13 contrastes a la vez.
    table["pearson_p_holm"] = holm_correction(table["pearson_p"])
    table["spearman_p_holm"] = holm_correction(table["spearman_p"])
    table["p_cuadr_holm"] = np.nan
    mask = table["p_cuadr"].notna()
    table.loc[mask, "p_cuadr_holm"] = holm_correction(table.loc[mask, "p_cuadr"])
    table = table.sort_values("spearman", key=np.abs, ascending=False)
    with pd.option_context("display.float_format", "{:.3g}".format):
        print(table[["pearson", "p_lo", "p_hi", "pearson_p_holm", "spearman", "s_lo", "s_hi", "spearman_p_holm",
                     "R2_lineal", "R2_cuadr", "p_cuadr_holm"]].to_string())
    gap = (table["spearman"].abs() - table["pearson"].abs()).sort_values(ascending=False)
    print(f"|Spearman| - |Pearson| (monótona pero no lineal si > 0): {gap.round(3).head(5).to_dict()}")
    lstat_log = stats.pearsonr(np.log(df["LSTAT"]), y).statistic
    print(f"LSTAT: Pearson {table.loc['LSTAT', 'pearson']:.3f} frente a {lstat_log:.3f} con log(LSTAT); "
          f"R² cuadrático {table.loc['LSTAT', 'R2_cuadr']:.3f} frente a lineal {table.loc['LSTAT', 'R2_lineal']:.3f}")
    rm = df["RM"]
    for lo, hi in [(3, 6), (6, 7), (7, 9)]:
        part = df[(rm >= lo) & (rm < hi)]
        slope = np.polyfit(part["RM"], part[TARGET], 1)[0]
        print(f"RM en [{lo}, {hi}): n={len(part)}, pendiente local {slope:.2f} (miles de $ por habitación)")

    order = [c for c in table.index if c not in BINARY + ORDINAL]
    fig, axes = plt.subplots(3, 4, figsize=(13, 9))
    for ax, col in zip(axes.ravel(), order):
        censored = y == CENSOR_VALUE
        ax.scatter(df.loc[~censored, col], y[~censored], s=6, alpha=0.45, color=ACCENT, edgecolor="none")
        ax.scatter(df.loc[censored, col], y[censored], s=8, alpha=0.8, color=ACCENT_2, edgecolor="none",
                   label="MEDV = 50")
        # LOWESS (frac = 0.4) como suavizador no paramétrico; si un valor ocupa más del 35 % de las filas
        # (ZN = 0), ampliamos la ventana para que cada vecindario tenga más de un valor de x.
        frac = max(0.4, df[col].value_counts(normalize=True).iloc[0] + 0.05)
        smooth = lowess(y, df[col], frac=frac, return_sorted=True)
        ax.plot(smooth[:, 0], smooth[:, 1], color=INK, linewidth=1.4, label="LOWESS")
        coef = np.polyfit(df[col], y, 1)
        xs = np.linspace(df[col].min(), df[col].max(), 50)
        ax.plot(xs, np.polyval(coef, xs), color=ACCENT_3, linestyle="--", linewidth=1, label="Recta MCO")
        ax.set_title(f"{col}: ρ_s = {table.loc[col, 'spearman']:.2f}, r = {table.loc[col, 'pearson']:.2f}",
                     fontsize=8.5)
        ax.set_xlabel(LABELS[col], fontsize=7)
        ax.set_ylabel("MEDV (miles de $)", fontsize=7)
    axes.ravel()[0].legend(fontsize=6.5, loc="upper right")
    for ax in axes.ravel()[len(order):]:
        ax.axis("off")
    fig.suptitle("Relación de cada variable continua con MEDV (ordenadas por |ρ de Spearman|)", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "feature_target_scatter", "Scatter plots of features against MEDV with LOWESS")
    return table


def analyse_categorical(df):
    # === 7. CHAS y RAD frente al objetivo (contrastes no paramétricos) ===
    section("7. CHAS y RAD frente al objetivo")
    y = df[TARGET]
    # Usamos contrastes de rangos porque MEDV no es normal y tiene un tope en 50.
    river, other = y[df["CHAS"] == 1], y[df["CHAS"] == 0]
    mw = stats.mannwhitneyu(river, other, alternative="two-sided")
    # Correlación biserial de rangos r = 2U/(n1 n2) - 1: tamaño del efecto en [-1, 1].
    rank_biserial = 2 * mw.statistic / (len(river) * len(other)) - 1
    print(f"CHAS=1 (n={len(river)}): mediana {river.median():.1f}; CHAS=0 (n={len(other)}): mediana {other.median():.1f}")
    print(f"Mann-Whitney U={mw.statistic:.0f}, p={mw.pvalue:.2e}, biserial de rangos r={rank_biserial:.3f}")
    print(f"MEDV = 50 con CHAS=1: {int((river == 50).sum())} de {len(river)}; con CHAS=0: {int((other == 50).sum())}")
    groups = [y[df["RAD"] == level] for level in RAD_LEVELS]
    kw = stats.kruskal(*groups)
    # Épsilon cuadrado = H (n + 1) / (n² - 1): proporción de varianza en rangos explicada por el grupo.
    n = len(y)
    epsilon2 = kw.statistic * (n + 1) / (n ** 2 - 1)
    print(f"Kruskal-Wallis RAD: H={kw.statistic:.1f}, p={kw.pvalue:.2e}, épsilon²={epsilon2:.3f}")
    rad_stats = df.groupby("RAD")[TARGET].agg(["count", "median", "mean"]).round(2)
    print(rad_stats.to_string())
    rest = y[df["RAD"] != 24]
    mw24 = stats.mannwhitneyu(y[df["RAD"] == 24], rest, alternative="two-sided")
    r24 = 2 * mw24.statistic / ((df["RAD"] == 24).sum() * len(rest)) - 1
    print(f"RAD=24 frente al resto: U={mw24.statistic:.0f}, p={mw24.pvalue:.2e}, biserial r={r24:.3f}")
    kw_no24 = stats.kruskal(*[y[df["RAD"] == level] for level in RAD_LEVELS[:-1]])
    print(f"Kruskal-Wallis sin RAD=24: H={kw_no24.statistic:.1f}, p={kw_no24.pvalue:.2e}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 3]})
    ax = axes[0]
    ax.boxplot([other, river], widths=0.55, medianprops={"color": INK},
               flierprops={"markersize": 2.5, "markerfacecolor": ACCENT_2, "markeredgecolor": "none"})
    ax.set_xticks([1, 2], [f"No (0)\nn={len(other)}", f"Sí (1)\nn={len(river)}"])
    ax.set_xlabel("CHAS (linda con el río)")
    ax.set_ylabel("MEDV (miles de $)")
    ax.set_title(f"CHAS: r biserial = {rank_biserial:.2f}")
    ax = axes[1]
    ax.boxplot(groups, widths=0.6, medianprops={"color": INK},
               flierprops={"markersize": 2.5, "markerfacecolor": ACCENT_2, "markeredgecolor": "none"})
    ax.set_xticks(range(1, len(RAD_LEVELS) + 1), [f"{lv}\nn={len(g)}" for lv, g in zip(RAD_LEVELS, groups)])
    ax.set_xlabel("RAD (índice de accesibilidad a autopistas radiales)")
    ax.set_ylabel("MEDV (miles de $)")
    ax.set_title(f"RAD: Kruskal-Wallis H = {kw.statistic:.0f}, ε² = {epsilon2:.2f}")
    fig.tight_layout()
    save_figure(fig, "categorical_by_target", "MEDV by CHAS and by RAD level")


def analyse_multicollinearity(df):
    # === 8. Multicolinealidad (correlaciones y VIF) ===
    section("8. Multicolinealidad")
    spearman = df[FEATURES + [TARGET]].corr(method="spearman")
    pearson = df[FEATURES + [TARGET]].corr(method="pearson")
    pairs = []
    for i, a in enumerate(FEATURES):
        for b in FEATURES[i + 1:]:
            pairs.append((a, b, pearson.loc[a, b], spearman.loc[a, b]))
    pairs = pd.DataFrame(pairs, columns=["a", "b", "pearson", "spearman"])
    top = pairs.reindex(pairs["pearson"].abs().sort_values(ascending=False).index).head(10)
    print("Pares con mayor |Pearson|:")
    print(top.round(3).to_string(index=False))
    tax_rad = df.groupby(df["RAD"] == 24)["TAX"].agg(["min", "max", "nunique"])
    print(f"TAX según RAD=24: {tax_rad.to_dict('index')}")
    block = (df["RAD"] == 24) & (df["TAX"] == 666) & (df["PTRATIO"] == 20.2) & (df["INDUS"] == 18.1)
    print(f"Filas con RAD=24, TAX=666, PTRATIO=20.2 e INDUS=18.1 a la vez: {int(block.sum())} "
          "(un mismo bloque de municipios con valores repetidos)")
    print(f"Pearson TAX-RAD: {pearson.loc['TAX', 'RAD']:.3f}; sin las filas RAD=24: "
          f"{df[df['RAD'] != 24][['TAX', 'RAD']].corr().iloc[0, 1]:.3f}")
    print(f"RAD=24 coincide fila a fila con TAX=666: {bool(((df['TAX'] == 666) == (df['RAD'] == 24)).all())}")

    # VIF con constante: en el esquema crudo (RAD numérica) y en el diseño de 20 columnas que verá el modelo.
    def vif_table(X):
        Xc = sm.add_constant(X)
        return pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])], index=X.columns)

    vif_raw = vif_table(df[FEATURES].astype(float))
    design = encode_design(df)
    vif_enc = vif_table(design)
    print("VIF (esquema crudo, RAD numérica):")
    print(vif_raw.sort_values(ascending=False).round(2).to_string())
    print("VIF (diseño de 20 columnas, RAD one-hot sin RAD_1):")
    print(vif_enc.sort_values(ascending=False).round(2).to_string())
    print(f"Variables con VIF > 5 (crudo): {vif_raw.index[vif_raw > 5].tolist()}; > 10: {vif_raw.index[vif_raw > 10].tolist()}")
    std = (design - design.mean()) / design.std()
    print(f"Número de condición del diseño estandarizado de 20 columnas: {np.linalg.cond(std.values):.1f}")
    # Belsley: columnas de norma 1, con constante y sin centrar; es la escala a la que se aplica su umbral de 30.
    belsley = sm.add_constant(design).to_numpy()
    belsley = belsley / np.linalg.norm(belsley, axis=0)
    indices = np.linalg.svd(belsley, compute_uv=False)
    indices = indices[0] / indices
    print(f"Número de condición de Belsley (con constante, sin centrar): {indices[-1]:.1f}; "
          f"índices > 30: {np.sort(indices[indices > 30]).round(1).tolist()}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    labels = FEATURES + [TARGET]
    # Mostramos Spearman (triángulo inferior) y Pearson (superior) en la misma matriz.
    combo = np.where(np.tril(np.ones_like(spearman, dtype=bool), -1), spearman.values, pearson.values)
    im = ax.imshow(combo, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j:
                ax.text(j, i, f"{combo[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(combo[i, j]) > 0.6 else INK)
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    ax.set_title("Correlaciones: Spearman (abajo) y Pearson (arriba)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Coeficiente de correlación")
    ax = axes[1]
    ordered = vif_raw.sort_values()
    colors = [ACCENT_2 if v > 5 else ACCENT for v in ordered]
    ax.barh(ordered.index, ordered.values, color=colors)
    ax.axvline(5, color=INK_SECONDARY, linestyle="--", linewidth=0.8)
    ax.axvline(10, color=INK, linestyle=":", linewidth=0.8)
    ax.set_xlabel("VIF (RAD como índice numérico)")
    ax.set_title("Factor de inflación de la varianza (líneas: 5 y 10)")
    fig.tight_layout()
    save_figure(fig, "correlation_vif", "Correlation heatmap and VIF of features")
    return vif_raw, vif_enc, spearman


def analyse_residuals(df):
    # === 9. Heterocedasticidad y residuos de un modelo lineal (solo diagnóstico) ===
    section("9. Heterocedasticidad y residuos de un modelo lineal (diagnóstico)")
    # Ajustamos MCO con el diseño de 20 columnas en todo el conjunto: no es una evaluación, solo un diagnóstico.
    X = sm.add_constant(encode_design(df))
    y = df[TARGET]
    model = sm.OLS(y, X).fit()
    resid, fitted = model.resid, model.fittedvalues
    print(f"MCO en las 506 filas: R²={model.rsquared:.3f}, R² ajustado={model.rsquared_adj:.3f}, "
          f"RMSE en entrenamiento={np.sqrt(np.mean(resid ** 2)):.3f}")
    bp = het_breuschpagan(resid, X)
    # Usamos la versión de Koenker (robusta a no normalidad, por defecto en statsmodels) porque los residuos no son
    # normales; no usamos White porque con 9 indicadores sus cuadrados repiten columnas y el diseño queda singular.
    print(f"Breusch-Pagan (Koenker): LM={bp[0]:.1f}, gl={X.shape[1] - 1}, p={bp[1]:.2e}")
    jb = stats.jarque_bera(resid)
    print(f"Residuos: asimetría {stats.skew(resid):.3f}, curtosis {stats.kurtosis(resid):.3f}, "
          f"Jarque-Bera p={jb.pvalue:.2e}")
    censored = y == CENSOR_VALUE
    print(f"Residuo medio en MEDV=50: {resid[censored].mean():.2f} (n={int(censored.sum())}); "
          f"en el resto: {resid[~censored].mean():.2f}")
    print(f"Predicciones negativas del MCO: {int((fitted < 0).sum())}")
    # Comparamos con log(MEDV) solo para saber si la heterocedasticidad viene de la escala del objetivo.
    log_model = sm.OLS(np.log(y), X).fit()
    bp_log = het_breuschpagan(log_model.resid, X)
    print(f"Con log(MEDV): Breusch-Pagan p={bp_log[1]:.2e} (solo referencia; el objetivo se mantiene en bruto)")
    # Varianza de los residuos por tercios de la predicción.
    tertiles = pd.qcut(fitted, 3, labels=["bajo", "medio", "alto"])
    print(f"Desviación de residuos por tercio de predicción: {resid.groupby(tertiles, observed=True).std().round(2).to_dict()}")
    coefs = model.params.drop("const").sort_values(key=np.abs, ascending=False)
    print(f"Coeficientes MCO más grandes en valor absoluto (escala original): {coefs.head(6).round(3).to_dict()}")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    ax.scatter(fitted[~censored], resid[~censored], s=7, alpha=0.5, color=ACCENT, edgecolor="none")
    ax.scatter(fitted[censored], resid[censored], s=10, alpha=0.9, color=ACCENT_2, edgecolor="none", label="MEDV = 50")
    smooth = lowess(resid, fitted, frac=0.4)
    ax.plot(smooth[:, 0], smooth[:, 1], color=INK, linewidth=1.3, label="LOWESS")
    ax.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    ax.set_xlabel("Valor ajustado (miles de $)")
    ax.set_ylabel("Residuo (miles de $)")
    ax.set_title("Residuos frente a ajustados")
    ax.legend(fontsize=7)
    ax = axes[1]
    scale = np.sqrt(np.abs(resid / resid.std()))
    ax.scatter(fitted, scale, s=7, alpha=0.5, color=ACCENT, edgecolor="none")
    smooth = lowess(scale, fitted, frac=0.4)
    ax.plot(smooth[:, 0], smooth[:, 1], color=INK, linewidth=1.3)
    ax.set_xlabel("Valor ajustado (miles de $)")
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
    # Ilustramos el min-max en las 506 filas; en el pipeline real TINTOlib lo ajusta solo en TRAIN.
    rows = []
    for col in CONTINUOUS + ORDINAL:
        x = df[col]
        scaled = (x - x.min()) / (x.max() - x.min())
        logx = np.log1p(x)
        scaled_log = (logx - logx.min()) / (logx.max() - logx.min())
        rows.append({"variable": col, "rango": x.max() - x.min(), "mediana_mm": scaled.median(),
                     "frac<0.1": (scaled < 0.1).mean(), "frac>0.9": (scaled > 0.9).mean(),
                     "mediana_mm_log1p": scaled_log.median(), "frac<0.1_log1p": (scaled_log < 0.1).mean()})
    table = pd.DataFrame(rows).set_index("variable")
    print(table.round(3).to_string())
    print(f"Rangos: de {df['NOX'].max() - df['NOX'].min():.2f} (NOX) a {df['TAX'].max() - df['TAX'].min():.0f} (TAX); "
          "sin escalar, TAX y B dominarían cualquier distancia entre variables")
    # Grupos de variables muy correlacionadas: las atribuciones pueden repartirse entre ellas.
    strong = [(a, b, round(spearman.loc[a, b], 2)) for i, a in enumerate(FEATURES) for b in FEATURES[i + 1:]
              if abs(spearman.loc[a, b]) >= 0.7]
    print(f"Pares con |ρ_s| >= 0.7 (atribuciones intercambiables): {strong}")
    print(f"Diseño de entrada: {encode_design(df).shape[1]} columnas (11 numéricas, CHAS y 8 indicadores de RAD): "
          f"{list(encode_design(df).columns)}")

    fig, axes = plt.subplots(2, 4, figsize=(13, 5.2))
    for k, col in enumerate(["CRIM", "ZN", "B", "LSTAT"]):
        x = df[col]
        scaled = (x - x.min()) / (x.max() - x.min())
        logx = np.log1p(x)
        scaled_log = (logx - logx.min()) / (logx.max() - logx.min())
        for row, (values, title, color) in enumerate([(scaled, "min-max", ACCENT), (scaled_log, "log1p + min-max", ACCENT_3)]):
            ax = axes[row, k]
            ax.hist(values, bins=np.linspace(0, 1, 26), color=color, alpha=0.85, edgecolor="white")
            ax.set_title(f"{col}: {title}", fontsize=8.5)
            ax.text(0.97, 0.93, f"<0.1: {100 * (values < 0.1).mean():.0f} %", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7, color=INK_SECONDARY)
            ax.set_xlabel("Valor escalado [0, 1] (intensidad del píxel)", fontsize=7)
            ax.set_ylabel("Frecuencia", fontsize=7)
    fig.suptitle("Efecto de la asimetría en el escalado min-max previo a TINTO", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "minmax_scaling_effect", "Min-max scaled values with and without log1p")


def run_analysis():
    df = load_for_analysis()
    analyse_schema(df)
    analyse_duplicates_missing(df)
    analyse_target(df)
    analyse_univariate(df)
    analyse_feature_target(df)
    analyse_categorical(df)
    _, _, spearman = analyse_multicollinearity(df)
    analyse_residuals(df)
    summarise_for_tinto_xai(df, spearman)


if __name__ == "__main__":
    run_analysis()
    # PARTE 2: LIMPIEZA, importada de cleanup.py (autocontenida: no usa ningún estado del análisis).
    run_cleanup()
