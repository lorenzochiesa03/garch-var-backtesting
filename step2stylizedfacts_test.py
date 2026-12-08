"""
step2.py
============
Analisi esplorativa dei rendimenti logaritmici.

  2a – Test di Jarque–Bera (normalità)
  2b – Test di Ljung–Box su r e r² (autocorrelazione / clustering vol.)
  2c – Analisi grafica focalizzata su SPY
       + Test ADF di stazionarietà
       + Sommario testuale finale
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.stattools import jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller

# ── Configurazione ────────────────────────────────────────────────────────────
ASSET  = "SPY"
LAGS   = [5, 10, 20]          # lag multipli per Ljung-Box
ALPHA  = 0.05                  # livello di significatività
WINDOW_SHORT = 30              # rolling vol. breve (giorni)
WINDOW_LONG  = 252             # rolling vol. lunga (1 anno)

OUT_TABLES  = "outputs/tables"
OUT_FIGURES = "outputs/figures"


# ── Utilità ───────────────────────────────────────────────────────────────────
def _setup_dirs():
    os.makedirs(OUT_TABLES,  exist_ok=True)
    os.makedirs(OUT_FIGURES, exist_ok=True)

#caricamento dati + controllo errori dir derivanti da step1
def _load_returns(path: str = "returns.csv") -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File non trovato: {path}")
    returns = pd.read_csv(path, index_col=0, parse_dates=True)
    if ASSET not in returns.columns:
        raise KeyError(f"'{ASSET}' non trovato in {path}. "
                       f"Colonne disponibili: {list(returns.columns)}")
    return returns


# ═══════════════════════════════════════════════════════════════════════════════
# 2a – Jarque–Bera
# ═══════════════════════════════════════════════════════════════════════════════
def run_jarque_bera(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Calcola il test JB per ogni asset.
    Statsmodels restituisce la kurtosis *ordinaria* (non excess).
    Sottraggo 3 per ottenere l'excess kurtosis.
    """
    rows = []
    for col in returns.columns:
        jb_stat, jb_pval, skew, kurt_ord = jarque_bera(returns[col].dropna())
        rows.append({
            "asset"         : col,
            "JB_stat"       : jb_stat,
            "p_value"       : jb_pval,
            "skewness"      : skew,
            "kurtosis_excess": kurt_ord - 3,   # excess kurtosis
            "reject_H0_5pct": jb_pval < ALPHA
        })
    return pd.DataFrame(rows).set_index("asset") #asset come indice


# ═══════════════════════════════════════════════════════════════════════════════
# 2b – Ljung–Box
# ═══════════════════════════════════════════════════════════════════════════════
def run_ljung_box(returns: pd.DataFrame, lags: list[int] = LAGS) -> pd.DataFrame:
    """
    Calcola il test LB sui rendimenti e sui rendimenti quadrati,per più valori di lag. 
    I p-value sono mantenuti come float (per coerenza con p-value futuri)
    """
    rows = []
    for col in returns.columns:
        r = returns[col].dropna()
        row = {"asset": col}
        for lag in lags:
            lb_r   = acorr_ljungbox(r,    lags=[lag], return_df=True)
            lb_sq  = acorr_ljungbox(r**2, lags=[lag], return_df=True)
            p_r    = float(lb_r["lb_pvalue"].iloc[0])
            p_sq   = float(lb_sq["lb_pvalue"].iloc[0])
            row[f"p_ret_lag{lag}"]       = p_r
            row[f"p_sq_lag{lag}"]        = p_sq
            row[f"reject_sq_lag{lag}"]   = p_sq < ALPHA   # clustering volatility
        rows.append(row)
    return pd.DataFrame(rows).set_index("asset")


# ═══════════════════════════════════════════════════════════════════════════════
# 2c – Grafici SPY
# ═══════════════════════════════════════════════════════════════════════════════
def plot_returns(r: pd.Series):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(r.index, r.values, alpha=0.7, linewidth=0.8)
    ax.set_title(f"{ASSET} – Log-Returns")
    ax.set_xlabel("Data")
    ax.set_ylabel("Log-Return")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT_FIGURES}/2_spy_returns.png", dpi=150)
    plt.close(fig)
    print("  [OK] Serie storica dei rendimenti")


def plot_distribution(r: pd.Series):
    """
    Istogramma + KDE vs Normale teorica con zoom sulle code.
    Le soglie di zoom usano percentili empirici (2.5° e 97.5°)
    anziché multipli arbitrari di std.
    """
    mu, std = r.mean(), r.std(ddof=1)
    x = np.linspace(r.min(), r.max(), 1000)
    p_norm = stats.norm.pdf(x, mu, std)

    left_thr  = np.percentile(r, 2.5)
    right_thr = np.percentile(r, 97.5)

    fig = plt.figure(figsize=(12, 8))
    gs  = fig.add_gridspec(2, 2, height_ratios=[2, 1])
    ax_main  = fig.add_subplot(gs[0, :])
    ax_left  = fig.add_subplot(gs[1, 0])
    ax_right = fig.add_subplot(gs[1, 1])

    # Pannello principale
    sns.histplot(r, bins=100, kde=True, stat="density",
                 color="steelblue", alpha=0.6,
                 label="Distribuzione empirica", ax=ax_main)
    ax_main.plot(x, p_norm, 'k', linewidth=2,
                 label=rf"Normale teorica ($\mu$={mu:.4f}, $\sigma$={std:.4f})")
    ax_main.set_title(f"{ASSET} – Distribuzione dei rendimenti vs Normale",
                      fontsize=13, fontweight="bold")
    ax_main.set_ylabel("Densità")
    ax_main.legend()
    ax_main.grid(True, alpha=0.3, linestyle="--")

    # Zoom coda sinistra (2.5° percentile)
    counts, edges = np.histogram(r, bins=100, density=True)
    left_mask  = edges[:-1] < left_thr
    right_mask = edges[1:]  > right_thr

    max_left_y  = counts[left_mask].max()  if left_mask.any()  else 0.01
    max_right_y = counts[right_mask].max() if right_mask.any() else 0.01

    for ax, xlim, ymax, title in [
        (ax_left,  (r.min(), left_thr),   max_left_y,  "Zoom Coda Sinistra (2.5° pct)"),
        (ax_right, (right_thr, r.max()),  max_right_y, "Zoom Coda Destra (97.5° pct)"),
    ]:
        sns.histplot(r, bins=100, kde=True, stat="density",
                     color="steelblue", alpha=0.6, ax=ax)
        ax.plot(x, p_norm, 'k', linewidth=2)
        ax.set_xlim(*xlim)
        ax.set_ylim(0, ymax * 1.3)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Log-rendimento")
        ax.grid(True, alpha=0.3, linestyle="--")

    ax_right.set_ylabel("")
    fig.tight_layout()
    fig.savefig(f"{OUT_FIGURES}/2_spy_distribution.png", dpi=150)
    plt.close(fig)
    print("  [OK] Istogramma + KDE vs Normale")


def plot_qq(r: pd.Series):
    fig, ax = plt.subplots(figsize=(8, 6))
    stats.probplot(r, dist="norm", plot=ax)    #crea funzione di confronto da statsmodels, r (returns empirici dei dati) vs dist teorica normale
    lines = ax.get_lines()
    if len(lines) >= 1:
        lines[0].set(color="dodgerblue",
                     markerfacecolor="dodgerblue",
                     markeredgecolor="dodgerblue")
    ax.set_title(f"{ASSET} – Q-Q Plot vs Normale")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT_FIGURES}/2_spy_qqplot.png", dpi=150)
    plt.close(fig)
    print("  [OK] Q-Q Plot")


def plot_acf_panel(r: pd.Series):
    for series, label, fname in [
        (r,    "Rendimenti",          "2_spy_acf_returns.png"),
        (r**2, "Rendimenti Quadrati", "2_spy_acf_sq_returns.png"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5))
        plot_acf(series, lags=40, ax=ax, alpha=0.05)
        ax.set_title(f"ACF {label} – {ASSET}")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(f"{OUT_FIGURES}/{fname}", dpi=150)
        plt.close(fig)
    print("  [OK] ACF rendimenti e rendimenti quadrati")


def plot_rolling_vol(r: pd.Series):
    """
    Volatilità rolling a 30 e 252 giorni (convenzione), annualizzata (×√252).
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    for ax, window, color, label in [
        (axes[0], WINDOW_SHORT, "firebrick",   f"Rolling {WINDOW_SHORT}d"),
        (axes[1], WINDOW_LONG,  "darkorange",  f"Rolling {WINDOW_LONG}d (annuale)"),
    ]:
        vol = r.rolling(window=window).std() * np.sqrt(252)  #calcolo volatilità rolling, annualizzata per avere percentuali leggibili
        ax.plot(vol.index, vol.values, color=color, alpha=0.8, linewidth=0.9)
        ax.set_title(f"{ASSET} – Volatilità {label} (annualizzata)", fontweight="bold")
        ax.set_ylabel("Volatilità annua")
        ax.grid(True, alpha=0.3)

    axes[1].set_xlabel("Data")
    fig.tight_layout()
    fig.savefig(f"{OUT_FIGURES}/2_spy_rolling_vol.png", dpi=150)
    plt.close(fig)
    print("  [OK] Volatilità rolling (30d e 252d, annualizzata)")


# ═══════════════════════════════════════════════════════════════════════════════
# Test ADF di stazionarietà
# ═══════════════════════════════════════════════════════════════════════════════
def run_adf(r: pd.Series) -> dict:
    """
    Augmented Dickey-Fuller su SPY.
    H0: la serie ha una radice unitaria (non stazionaria).
    """
    adf_stat, p_val, _, _, crit_vals, _ = adfuller(r, autolag="AIC")   # adfuller: test Augmented Dickey-Fuller di statsmodels
                                                                        
    return {                        
        "ADF_stat"   : adf_stat,
        "p_value"    : p_val,
        "crit_1pct"  : crit_vals["1%"],
        "crit_5pct"  : crit_vals["5%"],
        "crit_10pct" : crit_vals["10%"],
        "reject_H0"  : p_val < ALPHA
    }
   
    # autolag="AIC": sceglie automaticamente il numero di lag ottimale
    # restituisce: statistica, p-value, n_lags, n_obs, valori critici, info_criterion

# ═══════════════════════════════════════════════════════════════════════════════
# Sommario testuale
# ═══════════════════════════════════════════════════════════════════════════════
def print_summary(jb_df: pd.DataFrame,
                  lb_df: pd.DataFrame,
                  adf_res: dict) -> None:
    print("\n" + "═" * 60)
    print("  SOMMARIO ANALISI ESPLORATIVA")
    print("═" * 60)

    # Jarque-Bera
    n_reject = jb_df["reject_H0_5pct"].sum()
    print(f"\n[Normalità – Jarque–Bera @ {ALPHA*100:.0f}%]")
    print(f"  Asset analizzati : {len(jb_df)}")
    print(f"  Rifiutano H0     : {n_reject}/{len(jb_df)}")
    if n_reject == len(jb_df):
        print("  → Tutti gli asset mostrano non-normalità (code pesanti / asimmetria).")
    else:
        reject_list = jb_df[jb_df["reject_H0_5pct"]].index.tolist()
        print(f"  → Non-normalità rilevata in: {reject_list}")

    # Ljung-Box rendimenti quadrati (lag 10 come riferimento)
    lag_ref = 10 if 10 in LAGS else LAGS[-1]
    col_sq  = f"reject_sq_lag{lag_ref}"
    n_clust = lb_df[col_sq].sum() if col_sq in lb_df.columns else "N/A"
    print(f"\n[Clustering volatilità – Ljung–Box r² @ lag={lag_ref}]")
    print(f"  Asset con autocorrelazione significativa in r²: {n_clust}/{len(lb_df)}")
    print("  → Evidenza di clustering della volatilità: giustifica modelli GARCH.")

    # ADF
    print(f"\n[Stazionarietà – ADF ({ASSET})]")
    print(f"  ADF stat  : {adf_res['ADF_stat']:.4f}")
    print(f"  p-value   : {adf_res['p_value']:.6f}")
    print(f"  Soglie cv : 1% = {adf_res['crit_1pct']:.3f} | "
          f"5% = {adf_res['crit_5pct']:.3f} | "
          f"10% = {adf_res['crit_10pct']:.3f}")
    if adf_res["reject_H0"]:
        print(f"  → H0 rifiutata: i rendimenti {ASSET} sono stazionari.")
    else:
        print(f"  → H0 non rifiutata: verificare ulteriormente la stazionarietà.")

    print("\n" + "═" * 60)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    _setup_dirs()
    returns = _load_returns()            #carica dataset returns del csv
    r_spy   = returns[ASSET].dropna()          #per grafici e ADF

    # ── 2a: Jarque–Bera ───────────────────────────────────────────────────────
    print("\n[2a] Jarque–Bera...")
    jb_df = run_jarque_bera(returns)
    print(jb_df.round(6).to_string())       #calcola risultati jb per ogni colonna del dataframe returns richiamato con jb_df
    jb_df.to_csv(f"{OUT_TABLES}/2a_jarque_bera.csv")
    print(f"  Salvato: {OUT_TABLES}/2a_jarque_bera.csv")

    # ── 2b: Ljung–Box ─────────────────────────────────────────────────────────
    print("\n[2b] Ljung–Box...")
    lb_df = run_ljung_box(returns, lags=LAGS)
    pd.set_option("display.max_columns", None)  #pandas tronca la tabella, così viene mostrata per intero
    print(lb_df.round(6).to_string())
    lb_df.to_csv(f"{OUT_TABLES}/2b_ljung_box.csv")
    print(f"  Salvato: {OUT_TABLES}/2b_ljung_box.csv")

    # ── 2c: Grafici SPY ───────────────────────────────────────────────────────
    print(f"\n[2c] Grafici SPY...")
    plot_returns(r_spy)
    plot_distribution(r_spy)
    plot_qq(r_spy)
    plot_acf_panel(r_spy)
    plot_rolling_vol(r_spy)
    print(f"  Tutti i grafici in: {OUT_FIGURES}/")

    # ── ADF ───────────────────────────────────────────────────────────────────
    print("\n[ADF] Test di stazionarietà SPY...")
    adf_res = run_adf(r_spy)
    adf_series = pd.Series(adf_res, name=ASSET)
    adf_series.to_csv(f"{OUT_TABLES}/2c_adf_spy.csv")
    print(f"  Salvato: {OUT_TABLES}/2c_adf_spy.csv")

    # ── Sommario ──────────────────────────────────────────────────────────────
    print_summary(jb_df, lb_df, adf_res)


if __name__ == "__main__":
    main()