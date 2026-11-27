"""Análisis exploratorio del dataset DNA (primate splice-junction, OpenML 40670) seguido de su limpieza.

Ejecución: python dna_analysis.py (desde cualquier carpeta); genera las figuras en img/ y, con cleanup.py, escribe dna_cleaned.csv.
"""

# === 0. Configuración ===
import importlib.util
import sys
from pathlib import Path

import matplotlib

# Usamos el backend Agg para poder ejecutar el script sin entorno gráfico.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mutual_info_score

# La limpieza vive solo en cleanup.py: la cargamos por ruta (sin tocar sys.path) y sin escribir __pycache__.
sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("dna_cleanup", Path(__file__).resolve().parent / "cleanup.py")
dna_cleanup = importlib.util.module_from_spec(_spec)
sys.modules["dna_cleanup"] = dna_cleanup
_spec.loader.exec_module(dna_cleanup)
run_cleanup, section = dna_cleanup.run_cleanup, dna_cleanup.section

SEED = dna_cleanup.SEED
SCRIPT_DIR = Path(__file__).resolve().parent
IMG_DIR = SCRIPT_DIR / "img"
DPI = 200

# La procedencia (id, huella SHA-256) la fija cleanup.py; aquí añadimos la forma y las clases crudas esperadas.
OPENML_ID, EXPECTED_SHA256, RAW_TARGET = dna_cleanup.OPENML_ID, dna_cleanup.EXPECTED_SHA256, dna_cleanup.RAW_TARGET
EXPECTED_SHAPE = (3186, 181)
EXPECTED_CLASSES = {"1": 767, "2": 765, "3": 1654}

N_POSITIONS = 60
BITS = dna_cleanup.FEATURES
# Cada posición p (1..60) usa 3 bits A(3p-3), A(3p-2), A(3p-1) = indicadores de A, C y G; T = 000.
BIT_NUCLEOTIDES = ["A", "C", "G"]
NUCLEOTIDES = ["A", "C", "G", "T"]
# La unión está entre las posiciones 30 y 31: las numeramos -30..-1 y +1..+30 como en la documentación de UCI.
REL_POS = [p - 31 if p <= 30 else p - 30 for p in range(1, N_POSITIONS + 1)]
# La descripción de OpenML apunta a A61..A120 (numeración 1..180 de StatLog) como zona informativa: son las
# posiciones 21..40 (-10..+10), que con los nombres A0..A179 de OpenML son las columnas A60..A119.
CENTRAL = range(21, 41)

CLASSES = [0, 1, 2]
CLASS_NAMES = dna_cleanup.TARGET_NAMES
CLASS_LABELS = {0: "EI (donante, 0)", 1: "IE (aceptor, 1)", 2: "N (sin unión, 2)"}
CLASS_COLORS = {0: "#159f7c", 1: "#2a78d6", 2: "#eb6834"}
# Colores habituales en logos de secuencia.
NUC_COLORS = {"A": "#2e9e44", "C": "#2a63c9", "G": "#f2a900", "T": "#d1352b"}
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"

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


def bh_correction(p_values):
    """Corrección de Benjamini-Hochberg (controla FDR); solo como análisis de sensibilidad."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(ranked, 1.0)
    return adjusted


def cramers_v(x, y):
    """V de Cramér con corrección de sesgo de Bergsma (2013)."""
    table = pd.crosstab(x, y)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.values.sum()
    r, k = table.shape
    phi2_corr = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_corr = r - (r - 1) ** 2 / (n - 1)
    k_corr = k - (k - 1) ** 2 / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    return np.sqrt(phi2_corr / denom) if denom > 0 else np.nan


def chi2_permutation_pvalue(x, y, n_permutations=9999, seed=SEED):
    """p-valor de chi-cuadrado por permutación, válido con frecuencias esperadas bajas."""
    rng = np.random.default_rng(seed)
    x_codes, y_codes = pd.factorize(x)[0], pd.factorize(y)[0]
    observed = stats.chi2_contingency(pd.crosstab(x_codes, y_codes), correction=False)[0]
    count = sum(stats.chi2_contingency(pd.crosstab(x_codes, rng.permutation(y_codes)), correction=False)[0] >= observed
                for _ in range(n_permutations))
    return (count + 1) / (n_permutations + 1)


def mi_bits(x, y):
    """Información mutua plug-in en bits (mutual_info_score devuelve nats)."""
    return mutual_info_score(x, y) / np.log(2)


def decode_positions(bits):
    """Pasamos los 180 bits a 60 letras A/C/G/T (T cuando el triple es 000)."""
    values = bits[BITS].to_numpy().reshape(len(bits), N_POSITIONS, 3)
    letters = np.full(values.shape[:2], "T", dtype="<U1")
    for k, nuc in enumerate(BIT_NUCLEOTIDES):
        letters[values[:, :, k] == 1] = nuc
    return pd.DataFrame(letters, index=bits.index, columns=[f"P{p}" for p in range(1, N_POSITIONS + 1)])


def shade_junction(ax, x_central=(20.5, 40.5), x_junction=30.5):
    """Marcamos la zona central (A60..A119) y la unión entre las posiciones 30 y 31."""
    ax.axvspan(*x_central, color="#f0efec", zorder=0)
    ax.axvline(x_junction, color=INK, linestyle="--", linewidth=0.9)


def position_ticks(ax):
    # Etiquetamos 30 (-1) y no 31 (+1) para que no se solapen; la línea discontinua marca la unión.
    ticks = [1, 11, 21, 30, 40, 50, 60]
    ax.set_xticks(ticks, [f"{p}\n({REL_POS[p - 1]:+d})" for p in ticks], fontsize=7)


# ============================================================================
# PARTE 1: ANÁLISIS
# ============================================================================

def load_for_analysis():
    # === 1. Carga y procedencia ===
    section("1. Carga y procedencia")
    # fetch_verified (cleanup.py) usa la caché de scikit-learn, fuera del repositorio, y para si la huella cambia.
    data = dna_cleanup.fetch_verified()
    frame = data.frame
    digest = dna_cleanup.frame_sha256(frame)
    print(f"OpenML id={OPENML_ID}, nombre={data.details.get('name')}, versión={data.details.get('version')}")
    print(f"Forma: {frame.shape} (esperada {EXPECTED_SHAPE}); SHA-256 del CSV: {digest}")
    counts = frame[RAW_TARGET].astype(str).value_counts().to_dict()
    print(f"Clases crudas: {counts} (esperadas {EXPECTED_CLASSES})")
    # Fijamos también forma, clases y columnas; raise (no assert) para que valga igual con python -O.
    if frame.shape != EXPECTED_SHAPE or counts != EXPECTED_CLASSES or list(frame.columns) != BITS + [RAW_TARGET]:
        raise ValueError("OpenML 40670 ya no coincide en forma, clases o columnas")
    X = frame[BITS].astype(int)
    # Pasamos 1/2/3 a 0/1/2 (ei/ie/n) con el mismo mapa fijo de la limpieza.
    y = frame[RAW_TARGET].astype(int).map(dna_cleanup.TARGET_MAP).rename(dna_cleanup.TARGET)
    print("Primeras filas (12 primeros bits):")
    print(pd.concat([X.iloc[:, :12], y], axis=1).head().to_string())
    return X, y


def analyse_schema(X):
    # === 2. Esquema e invariante de 3 bits ===
    section("2. Esquema e invariante de 3 bits")
    values = np.unique(X.to_numpy())
    print(f"Valores distintos en los 180 bits: {values.tolist()}; ausentes: {int(X.isna().sum().sum())}")
    triples = X.to_numpy().reshape(len(X), N_POSITIONS, 3).sum(axis=2)
    # Comprobamos que cada triple tenga como mucho un 1: si no, la codificación A/C/G/T no sería válida.
    print(f"Suma por triple: {pd.Series(triples.ravel()).value_counts().sort_index().to_dict()}")
    print(f"Triples con más de un 1 (inválidos): {int((triples > 1).sum())}")
    print(f"Triples 000 (= T): {int((triples == 0).sum())} de {triples.size} ({100 * (triples == 0).mean():.1f} %)")
    if not (set(values) <= {0, 1} and (triples <= 1).all()):
        raise ValueError("Invariante de 3 bits roto")
    # Sin letra ambigua: UCI 69 trae N/D/R/S, pero StatLog las eliminó; aquí 000 siempre se lee como T.
    seqs = decode_positions(X)
    print(f"Letras decodificadas: {pd.Series(seqs.to_numpy().ravel()).value_counts().to_dict()}")
    print(f"Ejemplo de secuencia decodificada (fila 0): {''.join(seqs.iloc[0])}")
    return seqs


def nearest_hamming(codes_a, codes_b, same=False, chunk=250):
    """Distancia de Hamming (posiciones distintas) de cada fila de A a la fila más cercana de B."""
    a, b = np.asarray(codes_a), np.asarray(codes_b)
    best = np.empty(len(a), dtype=int)
    for start in range(0, len(a), chunk):
        dist = (a[start:start + chunk, None, :] != b[None, :, :]).sum(axis=2)
        if same:
            # Con A = B quitamos la distancia de cada fila a sí misma.
            dist[np.arange(dist.shape[0]), np.arange(start, start + dist.shape[0])] = N_POSITIONS + 1
        best[start:start + chunk] = dist.min(axis=1)
    return best


def analyse_duplicates(X, y, seqs):
    # === 3. Duplicados y etiquetas en conflicto ===
    section("3. Duplicados y etiquetas en conflicto")
    full = pd.concat([X, y], axis=1)
    dup_xy = int(full.duplicated().sum())
    dup_x = int(X.duplicated().sum())
    print(f"Duplicados exactos (bits + clase): {dup_xy} -> quedarían {len(full) - dup_xy} filas")
    print(f"Duplicados solo en bits: {dup_x} -> quedarían {len(full) - dup_x} filas")
    print(f"Duplicados exactos por clase: {full[full.duplicated()]['class'].map(CLASS_NAMES).value_counts().to_dict()}")
    group_sizes = full.groupby(list(full.columns)).size()
    print(f"Tamaño de los grupos repetidos: {group_sizes[group_sizes > 1].value_counts().sort_index().to_dict()}")
    # Buscamos patrones con más de una etiqueta: son contradicciones irreducibles para cualquier modelo.
    unique_xy = full.drop_duplicates()
    labels_per_x = unique_xy.groupby(BITS)["class"].nunique()
    conflicts = labels_per_x[labels_per_x > 1]
    print(f"Patrones de bits con más de una etiqueta: {len(conflicts)}")
    for key in conflicts.index:
        mask = (X == pd.Series(key, index=BITS)).all(axis=1)
        print(f"  Filas {mask[mask].index.tolist()}, etiquetas {y[mask].map(CLASS_NAMES).tolist()}, "
              f"secuencia {''.join(seqs.loc[mask].iloc[0])}")
    # Los casi duplicados (pocas posiciones distintas) también pueden inflar la accuracy si caen en train y test.
    near = nearest_hamming(seqs.loc[unique_xy.index].to_numpy(), seqs.loc[unique_xy.index].to_numpy(), same=True)
    print(f"Casi duplicados entre las {len(unique_xy)} filas únicas: con otra fila a 1 posición: {int((near <= 1).sum())}; "
          f"a <= 3 posiciones: {int((near <= 3).sum())}")
    return unique_xy


def analyse_target(y, y_dedup, seqs_d):
    # === 4. Balance del objetivo y estratificación ===
    section("4. Balance del objetivo y estratificación")
    rows = {}
    for name, series in [("crudo", y), ("sin duplicados", y_dedup)]:
        counts = series.value_counts().reindex(CLASSES)
        rows[name] = counts
        print(f"{name}: {dict(zip([CLASS_NAMES[c] for c in CLASSES], counts.tolist()))}, proporciones "
              f"{(counts / counts.sum()).round(3).tolist()}, ratio mayoritaria/minoritaria = {counts.max() / counts.min():.3f}")
    # Con ratio 2.47 no remuestreamos: estratificamos (la misma partición de cleanup.py) y vigilamos métricas macro.
    parts = dna_cleanup.split_train_val_test(y_dedup.to_frame())
    for name, part in zip(["train", "val", "test"], parts):
        shares = part[dna_cleanup.TARGET].value_counts(normalize=True).reindex(CLASSES).round(3).tolist()
        print(f"  {name}: n={len(part)}, proporciones {shares}")
    # Medimos cuántas filas de test tienen en train una secuencia casi igual: es una fuente de optimismo en test.
    train_idx, test_idx = parts[0].index, parts[2].index
    near = nearest_hamming(seqs_d.loc[test_idx].to_numpy(), seqs_d.loc[train_idx].to_numpy())
    close = y_dedup.loc[test_idx][near <= 3].map(CLASS_NAMES).value_counts().to_dict()
    print(f"  Filas de test con una de train a <= 3 posiciones: {int((near <= 3).sum())} de {len(test_idx)} {close}; "
          f"a <= 6: {int((near <= 6).sum())}")

    fig, ax = plt.subplots(figsize=(6, 3.8))
    counts = rows["sin duplicados"]
    bars = ax.bar([CLASS_LABELS[c] for c in CLASSES], counts.values, color=[CLASS_COLORS[c] for c in CLASSES], width=0.55)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 15, f"{value} ({100 * value / counts.sum():.1f} %)",
                ha="center", va="bottom", color=INK)
    ax.set_ylabel("Nº de secuencias")
    ax.set_title(f"Balance de la clase tras quitar duplicados (n = {counts.sum()}, ratio {counts.max() / counts.min():.2f})")
    ax.set_ylim(0, counts.max() * 1.15)
    save_figure(fig, "target_balance", "target class balance after deduplication")
    return {name: part.index for name, part in zip(["train", "val", "test"], parts)}


def nucleotide_frequencies(seqs):
    """Frecuencia de cada letra por posición (4 x 60)."""
    return pd.DataFrame({col: seqs[col].value_counts(normalize=True).reindex(NUCLEOTIDES, fill_value=0.0)
                         for col in seqs.columns})


def analyse_nucleotide_frequencies(seqs, y):
    # === 5. Frecuencias de nucleótidos por posición ===
    section("5. Frecuencias de nucleótidos por posición")
    overall = nucleotide_frequencies(seqs)
    print("Composición global:", pd.Series(seqs.to_numpy().ravel()).value_counts(normalize=True).round(3).to_dict())
    per_class = {c: nucleotide_frequencies(seqs[y == c]) for c in CLASSES}
    # Medimos lo que se aleja cada clase del total con la distancia de variación total por posición.
    for c in CLASSES:
        tvd = 0.5 * (per_class[c] - overall).abs().sum()
        top = tvd.sort_values(ascending=False).head(6)
        print(f"  {CLASS_NAMES[c]}: TVD máx frente al total en {[f'{k}({REL_POS[int(k[1:]) - 1]:+d})={v:.2f}' for k, v in top.items()]}")
    # La composición fuera del centro dice si las clases difieren también en contenido GC de fondo.
    for c in CLASSES:
        sub = seqs[y == c]
        flank = sub[[f"P{p}" for p in range(1, 61) if p not in CENTRAL]].to_numpy()
        print(f"  GC en flancos (fuera de -10..+10), {CLASS_NAMES[c]}: {np.isin(flank, ['G', 'C']).mean():.3f}")

    fig, axes = plt.subplots(3, 1, figsize=(12, 6.4), sharex=True)
    for ax, c in zip(axes, CLASSES):
        im = ax.imshow(per_class[c].values, aspect="auto", cmap="Blues", vmin=0, vmax=1,
                       extent=(0.5, 60.5, 3.5, -0.5), interpolation="nearest")
        ax.set_yticks(range(4), NUCLEOTIDES)
        ax.axvline(30.5, color=CLASS_COLORS[2] if c != 2 else INK, linestyle="--", linewidth=1)
        ax.set_title(f"{CLASS_LABELS[c]} (n = {int((y == c).sum())})", loc="left")
        ax.grid(False)
    position_ticks(axes[-1])
    axes[-1].set_xlabel("Posición en la secuencia (entre paréntesis, relativa a la unión)")
    fig.colorbar(im, ax=axes, shrink=0.8, label="Frecuencia del nucleótido")
    fig.suptitle("Frecuencia de cada nucleótido por posición y clase (línea discontinua = unión)", fontweight="bold")
    save_figure(fig, "nucleotide_frequency_by_class", "per-class position frequency heatmap of nucleotides")
    return overall, per_class


def analyse_information_content(per_class, y):
    # === 6. Contenido de información (logos de secuencia) por clase ===
    section("6. Contenido de información por clase")
    # IC = 2 - H (bits): 0 si la posición es uniforme, 2 si siempre es la misma letra.
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.2), sharex=True, sharey=True)
    ic_table = {}
    for ax, c in zip(axes, CLASSES):
        freqs = per_class[c]
        entropy = -(freqs * np.log2(freqs.where(freqs > 0, 1))).sum()
        # Corrección de muestra pequeña e(n) = 3 / (2 ln2 n); con n >= 670 es < 0.004 bits.
        correction = 3 / (2 * np.log(2) * int((y == c).sum()))
        ic = (2 - entropy - correction).clip(lower=0)
        ic_table[CLASS_NAMES[c]] = ic.values
        top = ic.sort_values(ascending=False).head(8)
        consensus = "".join(freqs[f"P{p}"].idxmax() for p in CENTRAL)
        print(f"  {CLASS_NAMES[c]}: IC total={ic.sum():.2f} bits, en -10..+10={ic.iloc[20:40].sum():.2f} "
              f"({100 * ic.iloc[20:40].sum() / ic.sum():.0f} %); máx en "
              f"{[f'{REL_POS[int(k[1:]) - 1]:+d}={v:.2f}' for k, v in top.items()]}; consenso -10..+10: "
              f"{consensus[:10]}|{consensus[10:]}")
        # Dibujamos un logo de barras apiladas: altura de cada letra = frecuencia x IC, la mayor arriba.
        for p in range(N_POSITIONS):
            col = freqs.iloc[:, p].sort_values()
            bottom = 0.0
            for nuc, f in col.items():
                height = f * ic.iloc[p]
                ax.bar(p + 1, height, bottom=bottom, width=0.9, color=NUC_COLORS[nuc], linewidth=0)
                if height > 0.25:
                    ax.text(p + 1, bottom + height / 2, nuc, ha="center", va="center", fontsize=6.5,
                            color="white", fontweight="bold")
                bottom += height
        shade_junction(ax)
        ax.set_ylabel("Bits")
        ax.set_title(f"{CLASS_LABELS[c]}: IC total = {ic.sum():.1f} bits", loc="left")
    position_ticks(axes[-1])
    axes[-1].set_xlabel("Posición (relativa a la unión); sombreado = A60..A119 (-10..+10)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=NUC_COLORS[n]) for n in NUCLEOTIDES]
    fig.legend(handles, NUCLEOTIDES, loc="upper right", ncol=4)
    fig.suptitle("Logos de secuencia por clase (contenido de información por posición)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_figure(fig, "sequence_logos_by_class", "per-class sequence logos (information content per position)")
    return pd.DataFrame(ic_table)


def analyse_bit_association(X, y):
    # === 7. Asociación de cada bit con la clase ===
    section("7. Asociación de cada bit con la clase")
    # Cada bit da una tabla 2x3: chi-cuadrado si todas las esperadas >= 5; si no, p por permutación (no hay Fisher RxC en SciPy).
    rows = []
    for col in BITS:
        table = pd.crosstab(X[col], y)
        if table.shape[0] < 2:
            rows.append({"bit": col, "chi2": 0.0, "p": 1.0, "test": "constante", "esp<5": 0})
            continue
        chi2, p, _, expected = stats.chi2_contingency(table, correction=False)
        low = int((expected < 5).sum())
        test = "chi-cuadrado"
        if low:
            test, p = "chi² permutación", chi2_permutation_pvalue(X[col], y)
        rows.append({"bit": col, "chi2": chi2, "p": p, "test": test, "esp<5": low})
    result = pd.DataFrame(rows).set_index("bit")
    result["posicion"] = [i // 3 + 1 for i in range(len(BITS))]
    result["rel"] = [REL_POS[i // 3] for i in range(len(BITS))]
    result["nucleotido"] = [BIT_NUCLEOTIDES[i % 3] for i in range(len(BITS))]
    # Holm como corrección principal (FWER, válida con cualquier dependencia, como en crx, CMC y Sick); BH solo como sensibilidad.
    result["p_Holm"] = holm_correction(result["p"])
    result["p_BH"] = bh_correction(result["p"])
    result["V_Cramer"] = [cramers_v(X[c], y) for c in BITS]
    result["MI_bits"] = [mi_bits(X[c], y) for c in BITS]
    print(f"Tests: {result['test'].value_counts().to_dict()}; tablas con esperadas < 5: {int((result['esp<5'] > 0).sum())}")
    sig_holm = result[result["p_Holm"] < 0.05]
    print(f"Bits significativos (Holm 0.05): {len(sig_holm)} de 180; con BH 0.05: {int((result['p_BH'] < 0.05).sum())}")
    central_bits = result["posicion"].isin(CENTRAL)
    print(f"  De los Holm-significativos, en A60..A119: {int(central_bits[sig_holm.index].sum())} de 60 bits centrales")
    print(f"Proporción de la suma de MI en A60..A119: {result.loc[central_bits, 'MI_bits'].sum() / result['MI_bits'].sum():.3f}")
    with pd.option_context("display.float_format", "{:.4g}".format):
        print("Top 15 bits por V de Cramér:")
        print(result.sort_values("V_Cramer", ascending=False).head(15)[
            ["posicion", "rel", "nucleotido", "chi2", "p_Holm", "V_Cramer", "MI_bits"]].to_string())
    # Comparamos con los atributos que cita la memoria de referencia (A84, A89, A92, A97, A159).
    print("Rango por V de los bits citados en la memoria de referencia:",
          {b: int(result["V_Cramer"].rank(ascending=False)[b]) for b in ["A84", "A89", "A92", "A97", "A159"]})

    fig, axes = plt.subplots(2, 1, figsize=(12, 5.8), sharex=True)
    x = np.arange(len(BITS))
    for ax, metric, label in [(axes[0], "V_Cramer", "V de Cramér"), (axes[1], "MI_bits", "Información mutua (bits)")]:
        for k, nuc in enumerate(BIT_NUCLEOTIDES):
            sub = result.iloc[k::3]
            ax.bar(x[k::3], sub[metric], width=0.9, color=NUC_COLORS[nuc], label=f"bit {nuc}")
        ns = result["p_Holm"] >= 0.05
        ax.scatter(x[ns.values], np.zeros(ns.sum()), marker="x", s=8, color=INK_SECONDARY, label="no significativo (Holm)")
        ax.axvspan(59.5, 119.5, color="#f0efec", zorder=0)
        ax.axvline(89.5, color=INK, linestyle="--", linewidth=0.9)
        ax.set_ylabel(label)
    axes[0].text(89.5, axes[0].get_ylim()[1], " unión", va="top", fontsize=7, color=INK)
    axes[0].legend(ncol=4, loc="upper left")
    ticks = [0, 30, 60, 90, 120, 150, 179]
    axes[1].set_xticks(ticks, [f"A{t}" for t in ticks])
    axes[1].set_xlabel("Bit (sombreado = A60..A119; discontinua = unión, entre A89 y A90)")
    fig.suptitle("Asociación de cada bit con la clase (2x3, chi-cuadrado)", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "bit_association", "Cramer's V and mutual information of each bit with the class")
    return result


def analyse_position_association(seqs, y, bit_result):
    # === 8. Asociación agregada por posición ===
    section("8. Asociación agregada por posición")
    # Tratamos cada posición como una variable de 4 letras: así T (000) entra en el test y los 3 bits no se cuentan tres veces.
    rows = []
    for p, col in enumerate(seqs.columns, start=1):
        table = pd.crosstab(seqs[col], y)
        chi2, pval, dof, expected = stats.chi2_contingency(table, correction=False)
        rows.append({"posicion": p, "rel": REL_POS[p - 1], "chi2": chi2, "gl": dof, "p": pval,
                     "esp<5": int((expected < 5).sum()), "V_Cramer": cramers_v(seqs[col], y), "MI_bits": mi_bits(seqs[col], y),
                     "suma_MI_bits": bit_result.loc[bit_result["posicion"] == p, "MI_bits"].sum()})
    pos = pd.DataFrame(rows).set_index("posicion")
    pos["p_Holm"] = holm_correction(pos["p"])
    # Sesgo plug-in de Miller-Madow: (r-1)(k-1) / (2 n ln2) bits, una referencia del "cero" de la MI.
    bias = 3 * 2 / (2 * len(y) * np.log(2))
    print(f"Posiciones significativas (Holm 0.05): {int((pos['p_Holm'] < 0.05).sum())} de 60; "
          f"tablas con esperadas < 5: {int((pos['esp<5'] > 0).sum())}; sesgo plug-in de MI ~ {bias:.4f} bits")
    central = pos.index.isin(CENTRAL)
    print(f"MI total {pos['MI_bits'].sum():.3f} bits; en -10..+10: {pos.loc[central, 'MI_bits'].sum():.3f} "
          f"({100 * pos.loc[central, 'MI_bits'].sum() / pos['MI_bits'].sum():.1f} %)")
    near = pos.index.isin(range(26, 36))
    print(f"En -5..+5: {100 * pos.loc[near, 'MI_bits'].sum() / pos['MI_bits'].sum():.1f} % de la MI")
    print(f"Correlación de Spearman entre MI de la posición y suma de MI de sus 3 bits: "
          f"{stats.spearmanr(pos['MI_bits'], pos['suma_MI_bits']).statistic:.3f}")
    with pd.option_context("display.float_format", "{:.4g}".format):
        print("Top 12 posiciones por MI:")
        print(pos.sort_values("MI_bits", ascending=False).head(12)[["rel", "chi2", "p_Holm", "V_Cramer", "MI_bits"]].to_string())
    outer = pos[~central]
    print(f"Fuera de -10..+10: MI media {outer['MI_bits'].mean():.4f} bits, máx {outer['MI_bits'].max():.4f} "
          f"(rel {int(outer['MI_bits'].idxmax()) - 31 if outer['MI_bits'].idxmax() <= 30 else int(outer['MI_bits'].idxmax()) - 30:+d})")

    fig, ax = plt.subplots(figsize=(12, 3.8))
    shade_junction(ax)
    ax.bar(pos.index, pos["MI_bits"], color=CLASS_COLORS[1], width=0.8, label="I(posición; clase)")
    ax.plot(pos.index, pos["suma_MI_bits"], color=INK, marker="o", markersize=2.5, linewidth=1,
            label="suma de I(bit; clase) de sus 3 bits")
    ax.axhline(bias, color=CLASS_COLORS[2], linestyle=":", linewidth=1, label="sesgo plug-in (cero práctico)")
    position_ticks(ax)
    ax.set_xlabel("Posición (relativa a la unión); sombreado = A60..A119")
    ax.set_ylabel("Información mutua (bits)")
    ax.legend(loc="upper left")
    ax.set_title(f"Información mutua de cada posición con la clase ({100 * pos.loc[central, 'MI_bits'].sum() / pos['MI_bits'].sum():.0f} % en -10..+10)")
    save_figure(fig, "position_mutual_information", "mutual information of each nucleotide position with the class")
    return pos


def analyse_motifs(seqs, y, split_index):
    # === 9. Motivos de sitio de corte (biología inferida) ===
    section("9. Motivos de sitio de corte (biología inferida)")
    # Donante (EI): el intrón empieza por GT en +1,+2. Aceptor (IE): el intrón acaba en AG en -2,-1.
    donor = seqs["P31"] + seqs["P32"]
    acceptor = seqs["P29"] + seqs["P30"]
    rows = []
    for c in CLASSES:
        mask = y == c
        rows.append({"clase": CLASS_NAMES[c], "GT en +1,+2": (donor[mask] == "GT").mean(),
                     "AG en -2,-1": (acceptor[mask] == "AG").mean()})
    table = pd.DataFrame(rows).set_index("clase")
    print(table.round(3).to_string())
    # Miramos el tracto de pirimidinas (C/T) aguas arriba del aceptor, típico de IE.
    upstream = seqs[[f"P{p}" for p in range(16, 28)]]  # -15..-4
    for c in CLASSES:
        print(f"  Pirimidinas (C/T) en -15..-4, {CLASS_NAMES[c]}: {np.isin(upstream[y == c].to_numpy(), ['C', 'T']).mean():.3f}")
    # Comprobamos si la regla GT/AG por sí sola separa las clases: da una referencia de lo que aprende un modelo.
    n_mask = y == 2
    print(f"  Secuencias N con GT en +1,+2 o AG en -2,-1: {((donor[n_mask] == 'GT') | (acceptor[n_mask] == 'AG')).mean():.3f}")
    rule = np.where(donor == "GT", 0, np.where(acceptor == "AG", 1, 2))
    print(f"  Exactitud de la regla 'GT -> EI, si no AG -> IE, si no N': {(rule == y.to_numpy()).mean():.3f}")
    # La CNN se evalúa en test, así que damos también la exactitud de la regla en cada partición.
    hits = pd.Series(rule == y.to_numpy(), index=y.index)
    print("  Exactitud de la regla por partición:", {name: round(float(hits.loc[idx].mean()), 3) for name, idx in split_index.items()})

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, motif, label in [(axes[0], "GT en +1,+2", "Donante: GT tras la unión (+1,+2)"),
                             (axes[1], "AG en -2,-1", "Aceptor: AG antes de la unión (-2,-1)")]:
        bars = ax.bar([CLASS_LABELS[c] for c in CLASSES], table[motif], color=[CLASS_COLORS[c] for c in CLASSES], width=0.55)
        for bar, value in zip(bars, table[motif]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{100 * value:.1f} %", ha="center", color=INK)
        ax.set_title(label)
        ax.set_ylim(0, 1.12)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("Proporción de secuencias")
    fig.suptitle("Motivos canónicos de corte por clase (lectura biológica inferida)", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "splice_motifs", "share of GT donor and AG acceptor motifs per class")
    return table


def analyse_redundancy(X, seqs, y):
    # === 10. Redundancia, bits casi constantes y dependencia entre posiciones ===
    section("10. Redundancia y dependencia entre posiciones")
    # Dentro de un triple los bits son excluyentes por construcción: es estructura de la codificación, no colinealidad.
    within = []
    for p in range(N_POSITIONS):
        block = X.iloc[:, 3 * p:3 * p + 3]
        corr = block.corr().to_numpy()
        within.extend(corr[np.triu_indices(3, 1)])
    print(f"Correlación dentro de triples (estructural): media {np.mean(within):.3f}, rango [{np.min(within):.3f}, {np.max(within):.3f}]")
    # Medimos el bit dominante: por encima del 95 % la columna apenas varía.
    dominant = X.apply(lambda s: s.value_counts(normalize=True).iloc[0])
    print(f"Bits constantes: {int((X.nunique() == 1).sum())}; casi constantes (>95 %): "
          f"{dominant[dominant > 0.95].round(3).to_dict() or 'ninguno'}")
    print(f"Proporción de unos por bit: mín {X.mean().min():.3f} ({X.mean().idxmin()}), máx {X.mean().max():.3f} ({X.mean().idxmax()})")
    # Entre posiciones usamos V de Cramér 4x4 (sesgo corregido); también dentro de cada clase para separar
    # la dependencia real de la inducida por mezclar clases con perfiles distintos.
    cols = list(seqs.columns)
    codes = seqs.apply(lambda s: pd.Categorical(s, categories=NUCLEOTIDES).codes)
    matrix = np.eye(N_POSITIONS)
    for i in range(N_POSITIONS):
        for j in range(i + 1, N_POSITIONS):
            matrix[i, j] = matrix[j, i] = cramers_v(codes.iloc[:, i], codes.iloc[:, j])
    upper = pd.Series(matrix[np.triu_indices(N_POSITIONS, 1)],
                      index=[f"{REL_POS[i]:+d}~{REL_POS[j]:+d}" for i, j in zip(*np.triu_indices(N_POSITIONS, 1))])
    print(f"V entre posiciones (global): mediana {upper.median():.3f}, p99 {upper.quantile(0.99):.3f}, máx {upper.max():.3f}")
    print("Pares más dependientes:", upper.sort_values(ascending=False).head(6).round(3).to_dict())
    adjacent = np.array([matrix[i, i + 1] for i in range(N_POSITIONS - 1)])
    print(f"V entre posiciones adyacentes: mediana {np.median(adjacent):.3f}")
    # Dentro de cada clase solo usamos posiciones con letra dominante < 90 %: si una posición es casi constante
    # (p. ej. G en +1 en EI, 678 de 679), V queda dominada por una o dos celdas y no mide dependencia real.
    for c in CLASSES:
        sub = codes[y == c]
        varied = [k for k in range(N_POSITIONS) if sub.iloc[:, k].value_counts(normalize=True).iloc[0] < 0.9]
        adj = [cramers_v(sub.iloc[:, k], sub.iloc[:, k + 1]) for k in varied if k + 1 in varied]
        far = [cramers_v(sub.iloc[:, k], sub.iloc[:, k + 10]) for k in varied if k + 10 in varied]
        print(f"  Dentro de {CLASS_NAMES[c]} ({len(varied)} posiciones no casi constantes): V adyacentes mediana "
              f"{np.median(adj):.3f} (máx {np.max(adj):.3f}); V a distancia 10 mediana {np.median(far):.3f}")
    # Rango numérico de la matriz de bits: la exclusividad de los triples no reduce el rango (T = 000 rompe la suma = 1).
    print(f"Rango de la matriz de bits: {np.linalg.matrix_rank(X.to_numpy().astype(float))} de 180")

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    shown = matrix.copy()
    np.fill_diagonal(shown, np.nan)
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=max(0.3, np.nanmax(shown)), extent=(0.5, 60.5, 60.5, 0.5))
    ax.axvline(30.5, color=INK, linestyle="--", linewidth=0.8)
    ax.axhline(30.5, color=INK, linestyle="--", linewidth=0.8)
    position_ticks(ax)
    ax.set_yticks([1, 10, 20, 30, 40, 50, 60])
    ax.set_xlabel("Posición (relativa a la unión)")
    ax.set_ylabel("Posición")
    ax.grid(False)
    ax.set_title("Dependencia entre posiciones (V de Cramér 4x4)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="V de Cramér (sesgo corregido)")
    save_figure(fig, "position_dependence", "Cramer's V between nucleotide positions")
    return matrix


def summarise_for_tinto_xai(X, pos):
    # === 11. Implicaciones para TINTO y XAI ===
    section("11. Implicaciones para TINTO y XAI")
    print(f"Entrada de TINTOlib: {X.shape[1]} columnas binarias -> valores de entrada 0 o 1 tras el escalado (min-max deja 0/1).")
    print(f"Proporción de valores de entrada a 1: {X.to_numpy().mean():.3f}; el 0 es mayoría y T solo se ve como ausencia de los 3 bits.")
    print("Los 3 bits de una posición son una sola variable: atribuciones a sumar por posición (60) y a leer por letra.")
    top_pos = pos.sort_values("MI_bits", ascending=False).head(8)
    print(f"Referencia de importancia por posición (MI): {[f'{REL_POS[p - 1]:+d}' for p in top_pos.index]}")


def run_analysis():
    X, y = load_for_analysis()
    seqs = analyse_schema(X)
    unique_xy = analyse_duplicates(X, y, seqs)
    # A partir de aquí analizamos las filas que entran en el modelo: 3002 con DROP_EXACT_DUPLICATES = True.
    model_rows = unique_xy if dna_cleanup.DROP_EXACT_DUPLICATES else pd.concat([X, y], axis=1)
    Xd, yd = model_rows[BITS], model_rows["class"]
    seqs_d = seqs.loc[model_rows.index]
    split_index = analyse_target(y, yd, seqs_d)
    overall, per_class = analyse_nucleotide_frequencies(seqs_d, yd)
    analyse_information_content(per_class, yd)
    bit_result = analyse_bit_association(Xd, yd)
    pos = analyse_position_association(seqs_d, yd, bit_result)
    analyse_motifs(seqs_d, yd, split_index)
    analyse_redundancy(Xd, seqs_d, yd)
    summarise_for_tinto_xai(Xd, pos)


if __name__ == "__main__":
    run_analysis()
    # PARTE 2: LIMPIEZA, importada de cleanup.py (autocontenida: no usa ningún estado del análisis).
    run_cleanup()
