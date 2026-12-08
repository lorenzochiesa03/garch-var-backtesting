"""
step3_garch.py
==============
Stima GARCH(1,1) sui log-return di SPY.
- Modellazione della volatilità condizionata (GARCH)
- Confronto volatilità rolling vs GARCH (scala annualizzata)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import scipy.stats as stats
from arch import arch_model
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

# ── Configurazione ────────────────────────────────────────────────────────────
ASSET       = "SPY"
ROLL_WINDOW = 30  #richiamata nel main, flessibilità per cambiare parametri
ALPHA       = 0.05
TRADING_DAYS = 252          # giorni di mercato per annualizzazione

OUT_TABLES  = "outputs/tables"
OUT_FIGURES = "outputs/figures"


# ── Utilità ───────────────────────────────────────────────────────────────────
def _setup_dirs():
    os.makedirs(OUT_TABLES,  exist_ok=True)
    os.makedirs(OUT_FIGURES, exist_ok=True)


def _load_returns(path: str = "returns.csv") -> pd.Series:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File non trovato: {path}")
    returns = pd.read_csv(path, index_col=0, parse_dates=True)
    if ASSET not in returns.columns:
        raise KeyError(f"'{ASSET}' non trovato in {path}.")
    return returns[ASSET].dropna().rename(ASSET)


def _annualize(vol: pd.Series) -> pd.Series:
    """Converte volatilità giornaliera in annualizzata (×√252)."""
    return vol * np.sqrt(TRADING_DAYS)


# ═══════════════════════════════════════════════════════════════════════════════
# Volatilità rolling
# ═══════════════════════════════════════════════════════════════════════════════
def rolling_volatility(r: pd.Series, window: int) -> pd.Series:
    """Rolling std giornaliera (decimali)."""                             #fatta per confronto grafico con GARCH
    return r.rolling(window=window).std().rename("vol_rolling")


# ═══════════════════════════════════════════════════════════════════════════════
# Stima GARCH
# ═══════════════════════════════════════════════════════════════════════════════
def garch_volatility(r: pd.Series, dist: str = "t"):
    """
    Stima GARCH(1,1) con distribuzione scelta.

    La stima avviene su rendimenti in percentuale (×100) per migliorare
    la stabilità numerica dell'ottimizzatore; la volatilità condizionata
    viene poi riconvertita in decimali (/100) prima di essere restituita.

    Parametri
    ----------
    r    : pd.Series di log-returns (decimali), caricati da csv returns
    dist : 'normal', 't', 'skewt'

    Returns
    -------
    cond_vol : pd.Series  — volatilità condizionata giornaliera (decimali)
    res      : ARCHModelResult
    """
    r = r.dropna()           #GARCH non viene stimato con NaN nella serie
    r_pct = 100 * r          # scala percentuale → stabilità numerica

    model = arch_model(
        r_pct,
        vol="Garch",
        p=1, q=1,
        mean="Constant",
        dist=dist,
    )
    res = model.fit(disp="off") #stima parametri modello

    # Controllo convergenza
    if res.convergence_flag != 0:
        print(f"  GARCH non convergito! (flag={res.convergence_flag})")
        print(f"     Parametri stimati al momento dell'uscita:\n{res.params}")

    # Riconversione in decimali
    cond_vol = (res.conditional_volatility / 100.0).rename("vol_garch") #riporta in decimali la volatilità condizionata stimata (era stimata su rendimenti percentuali)
    return cond_vol, res



# ═══════════════════════════════════════════════════════════════════════════════
# Confronto distribuzioni
# ═══════════════════════════════════════════════════════════════════════════════
def compare_distributions(r: pd.Series,
                           distributions: list = None) -> tuple[pd.DataFrame, object]: #distributions è la lista di distribbuzioni da testare
    """
    Stima GARCH(1,1) con più distribuzioni e confronta AIC / BIC / log-likelihood.
    Restituisce anche il risultato della stima migliore (BIC minimo)
    per evitare di ri-stimare il modello nel main.

    Returns
    -------
    df       : pd.DataFrame con AIC, BIC, log-likelihood, alpha+beta
    best_res : ARCHModelResult della distribuzione con BIC minimo
    """
    if distributions is None:
        distributions = ["normal", "t", "skewt"]   #utilizzati direttamente da arch

    rows     = []   #inizializzazione lista dei risultati
    best_res = None
    best_bic = np.inf  #in questo modo rendo migliore all'inizio ogni modello

    for d in distributions:
        _, res = garch_volatility(r, dist=d)     #_ ignora la funzione con_vol precedente e tengo solo i risultati res, usa la funzione prec.
        alpha = res.params.get("alpha[1]", np.nan)
        beta  = res.params.get("beta[1]",  np.nan)
        rows.append({
            "dist"        : d,
            "AIC"         : res.aic,
            "BIC"         : res.bic,
            "log_lik"     : res.loglikelihood,
            "alpha+beta"  : alpha + beta,
        })

        if res.bic < best_bic:        #scelgo il modello migliore 
            best_bic = res.bic
            best_res = res

    df = pd.DataFrame(rows).set_index("dist").sort_values("BIC")
    return df, best_res  #df = confronta modelli, best_res = modello migliore


# ═══════════════════════════════════════════════════════════════════════════════
# Diagnostiche
# ═══════════════════════════════════════════════════════════════════════════════
def diagnostic_tests(res) -> dict:
    """
    Diagnostiche post-stima sul modello GARCH:
      - Ljung-Box sui residui standardizzati         (autocorrelazione lineare)
      - Ljung-Box sui residui standardizzati²         (eteroschedasticità residua)
      - ARCH-LM sui residui standardizzati            (eteroschedasticità residua)
    """
    std_resid = res.std_resid.dropna()   #residui normalizzati per la volatilità (residui standardizzati)

    # Ljung-Box su residui
    lb_r  = acorr_ljungbox(std_resid,    lags=[10], return_df=True)
    # Ljung-Box su residui²
    lb_sq = acorr_ljungbox(std_resid**2, lags=[10], return_df=True)
    # ARCH-LM
    arch_stat, arch_pval, _, _ = het_arch(std_resid, nlags=5)

    lb_stat   = float(lb_r["lb_stat"].iloc[0])        #estrazione valore
    lb_pval   = float(lb_r["lb_pvalue"].iloc[0])
    lb_sq_stat = float(lb_sq["lb_stat"].iloc[0])
    lb_sq_pval = float(lb_sq["lb_pvalue"].iloc[0])

    results = {
        "lb_stat"     : lb_stat,
        "lb_pval"     : lb_pval,
        "lb_sq_stat"  : lb_sq_stat,
        "lb_sq_pval"  : lb_sq_pval,
        "arch_lm_stat": arch_stat,
        "arch_lm_pval": arch_pval,
    }
   
    print("\n── Diagnostiche post-stima ──────────────────────────────────")
    print(f"  Ljung-Box residui   (lag=10): stat={lb_stat:.3f},  p={lb_pval:.4f}"
          + ("  ✅" if lb_pval   > ALPHA else "  ⚠️  autocorrelazione residua"))
    print(f"  Ljung-Box residui²  (lag=10): stat={lb_sq_stat:.3f},  p={lb_sq_pval:.4f}"
          + ("  ✅" if lb_sq_pval > ALPHA else "  ⚠️  eteroschedasticità residua"))
    print(f"  ARCH-LM             (lag= 5): stat={arch_stat:.3f},  p={arch_pval:.4f}"
          + ("  ✅" if arch_pval  > ALPHA else "  ⚠️  eteroschedasticità residua"))

    return results



# ═══════════════════════════════════════════════════════════════════════════════
# Grafici
# ═══════════════════════════════════════════════════════════════════════════════
def plot_volatility(vol_df: pd.DataFrame, best_dist: str):
    """
    Confronto rolling vol vs GARCH vol — entrambe annualizzate (×√252).
    """
    vol_ann = _annualize(vol_df)          # annualizza entrambe le colonne

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(vol_ann.index, vol_ann["vol_rolling"],
            label=f"Rolling volatility ({ROLL_WINDOW}d)", alpha=0.7, linewidth=0.9)
    ax.plot(vol_ann.index, vol_ann["vol_garch"],
            label=f"GARCH(1,1) [{best_dist}]", linewidth=1.2)
    ax.set_title(f"Volatilità annualizzata — {ASSET}")
    ax.set_ylabel("Volatilità annua (√252 × σ giorn.)")
    ax.set_xlabel("Data")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = f"{OUT_FIGURES}/3a_volatility_garch_{ASSET}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Salvato: {path}")


def plot_diagnostics(res, best_dist: str):
    """
    Pannello diagnostico 2×2:
      1. Residui standardizzati nel tempo
      2. ACF dei residui standardizzati²
      3. Istogramma + KDE + N(0,1)
      4. QQ-plot vs distribuzione stimata (t o normale)
    """
    std_resid = res.std_resid.dropna()

    # Distribuzione teorica per QQ-plot: t se disponibile, altrimenti normale
    if best_dist in ("t", "skewt") and "nu" in res.params:                # Nota: arch salva i gradi di libertà come "nu" sia per "t" che per "skewt"
        nu      = res.params["nu"]
        qq_dist = stats.t(df=nu)
        qq_label = f"t (ν={nu:.2f})"
    else:
        qq_dist  = stats.norm
        qq_label = "N(0,1)"

    fig = plt.figure(figsize=(13, 9))
    gs  = gridspec.GridSpec(2, 2, figure=fig)

    # 1. Residui nel tempo
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(std_resid.index, std_resid.values, linewidth=0.6, color="steelblue")
    ax1.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax1.set_title("Residui standardizzati")

    # 2. ACF residui²
    ax2 = fig.add_subplot(gs[0, 1])
    plot_acf(std_resid**2, lags=30, ax=ax2, zero=False, alpha=0.05)
    ax2.set_title("ACF residui standardizzati²")

    # 3. Istogramma + KDE + N(0,1)
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(std_resid, bins=60, density=True, alpha=0.5,
             color="steelblue", label="Empirica")
    xgrid = np.linspace(std_resid.min(), std_resid.max(), 300)
    ax3.plot(xgrid, stats.norm.pdf(xgrid), "r--", linewidth=1.5, label="N(0,1)")
    kde = stats.gaussian_kde(std_resid)
    ax3.plot(xgrid, kde(xgrid), "k-", linewidth=1.5, label="KDE")
    ax3.legend(fontsize=8)
    ax3.set_title("Distribuzione residui standardizzati")

    # 4. QQ-plot vs distribuzione stimata
    ax4 = fig.add_subplot(gs[1, 1])
    stats.probplot(std_resid, dist=qq_dist, plot=ax4)
    ax4.set_title(f"QQ-plot vs {qq_label}")

    fig.suptitle(f"GARCH(1,1) [{best_dist}] diagnostics — {ASSET}",
                 fontsize=13, y=1.01)
    fig.tight_layout()
    path = f"{OUT_FIGURES}/3a_garch_diagnostics_{ASSET}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Salvato: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    _setup_dirs()
    r = _load_returns()

    # ── Confronto distribuzioni ───────────────────────────────────────────────
    print("[1] Confronto distribuzioni (AIC / BIC / log-lik)...")
    dist_df, best_res = compare_distributions(r)
    print(dist_df.round(4).to_string())
    dist_df.to_csv(f"{OUT_TABLES}/3a_garch_dist_comparison_{ASSET}.csv")

    best_dist = dist_df.index[0]
    print(f"\n  → Distribuzione selezionata (BIC minimo): {best_dist}")

    # ── Volatilità rolling ────────────────────────────────────────────────────
    print("\n[2] Volatilità rolling...")
    vol_roll  = rolling_volatility(r, ROLL_WINDOW)
    vol_garch = (best_res.conditional_volatility / 100.0).rename("vol_garch")

    vol_df = pd.concat([vol_roll, vol_garch], axis=1).dropna()
    vol_df.to_csv(f"{OUT_TABLES}/3a_volatility_garch_{ASSET}.csv")
    print(f"  Salvato: {OUT_TABLES}/3a_volatility_garch_{ASSET}.csv")

    # ── Diagnostiche ──────────────────────────────────────────────────────────
    print("\n[3] Diagnostiche post-stima...")
    diag = diagnostic_tests(best_res)

    # ── Salvataggio summary ───────────────────────────────────────────────────
    summary_path = f"{OUT_TABLES}/3a_garch_summary_{ASSET}.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(best_res.summary().as_text())
        f.write("\n\n── Diagnostiche post-stima ──\n")
        f.write(f"Ljung-Box residui   (lag=10): stat={diag['lb_stat']:.3f},  p={diag['lb_pval']:.4f}\n")
        f.write(f"Ljung-Box residui²  (lag=10): stat={diag['lb_sq_stat']:.3f},  p={diag['lb_sq_pval']:.4f}\n")
        f.write(f"ARCH-LM             (lag= 5): stat={diag['arch_lm_stat']:.3f},  p={diag['arch_lm_pval']:.4f}\n")
    print(f"  Salvato: {summary_path}")

    # ── Grafici ───────────────────────────────────────────────────────────────
    print("\n[4] Grafici...")
    plot_volatility(vol_df, best_dist)
    plot_diagnostics(best_res, best_dist)

    # ── Output terminale ──────────────────────────────────────────────────────
    print("\n── Parametri stimati GARCH(1,1) ─────────────────────────────")
    print(best_res.params.round(6))
    alpha = best_res.params["alpha[1]"]
    beta  = best_res.params["beta[1]"]
    print(f"\n  Persistenza (alpha + beta) = {alpha + beta:.4f}")
    print("  Nota: valori vicini a 1 indicano alta persistenza della volatilità.")


if __name__ == "__main__":
    main()