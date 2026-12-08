"""
step3b_var_insample.py
=====================
VaR in-sample su SPY: confronto tra metodo storico, parametrico normale
e GARCH condizionato, a due livelli di confidenza (95% e 99%).

Scopo:
 – VaR in-sample: misure statiche vs dinamiche
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from arch import arch_model
from arch.univariate.distribution import SkewStudent
from scipy.stats import norm, t as student_t

# ── Configurazione ────────────────────────────────────────────────────────────
ASSET      = "SPY"
LEVELS     = [0.95, 0.99]          # livelli di confidenza
BEST_DIST  = "skewstudent"         # distribuzione scelta nello step 4
                                   # coerente con step 6b, 7b, 8

OUT_TABLES  = "outputs/tables"
OUT_FIGURES = "outputs/figures"


# ── Utilità ───────────────────────────────────────────────────────────────────
def _setup_dirs():
    os.makedirs(OUT_TABLES,  exist_ok=True)
    os.makedirs(OUT_FIGURES, exist_ok=True)


def _load_returns(path: str = "returns.csv") -> pd.Series:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File non trovato: {path}")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if ASSET not in df.columns:
        raise KeyError(f"'{ASSET}' non trovato in {path}.")
    return df[ASSET].dropna().rename(ASSET)


def _quantile(level: float) -> float:
    """Quantile normale per il livello di confidenza dato (es. 0.95 → ppf(0.05))."""
    return norm.ppf(1 - level)


def _skewt_quantile(alpha: float, eta: float, lam: float) -> float:
    """
    Quantile della Skewed Student-t standardizzata usata internamente da arch.
    Non serve riscalaggio: arch normalizza la distribuzione a varianza 1.
    """
    return SkewStudent().ppf(alpha, [eta, lam])


# ═══════════════════════════════════════════════════════════════════════════════
# Metodi VaR
# ═══════════════════════════════════════════════════════════════════════════════
def var_historical(r: pd.Series, levels: list) -> dict:
    """VaR storico: percentile empirico della distribuzione dei rendimenti."""
    return {lvl: -np.percentile(r, (1 - lvl) * 100) for lvl in levels}              #percentile basso dei rendimenti è spesso negativo, riporto dunque VaR come numero positivo che rappresenta una perdita

def var_parametric_normal(r: pd.Series, levels: list) -> dict:
    """VaR parametrico normale: media + z * sigma (costante nel tempo)."""
    mu, sigma = r.mean(), r.std(ddof=1)
    return {lvl: -(mu + _quantile(lvl) * sigma) for lvl in levels}


def var_garch(r: pd.Series, levels: list,
              dist: str = BEST_DIST) -> tuple[dict, pd.DataFrame, object]:
    """
    VaR condizionato GARCH(1,1).
    Usa mean='Constant' e la distribuzione scelta nello step 4 per coerenza.
    Restituisce:
      - scalari: VaR medio in-sample per ogni livello
      - serie temporali: VaR_t per ogni livello (pd.DataFrame)
      - res: ARCHModelResult
    """
    r_pct = 100 * r
    model = arch_model(r_pct, mean="Constant", vol="Garch",
                       p=1, q=1, dist=dist)                  #costruisco un modello GARCH, dal main riprende best_dist dello step precedente
    res = model.fit(disp="off")

    if res.convergence_flag != 0:
        print(f"  ⚠️  GARCH non convergito (flag={res.convergence_flag})")

    mu_hat   = res.params.get("Const", 0.0) / 100.0   # riconversione in decimali della media stimata dal modello
    cond_vol = res.conditional_volatility / 100.0     #stesso ma con la varianza condizionata stimata da GARCH


    # COSTRUZIONE QUANTILI VaR
    # --> Dipendono dalla distribuzione scelta

    var_series = {}

    for lvl in levels:
        alpha = 1 - lvl   # es. 0.95 -> 0.05

    # 1) quantile distribuzione scelta
        if dist in ("skewstudent", "skewt"):
            if "eta" in res.params and "lambda" in res.params:
                eta = res.params["eta"]        # code
                lam = res.params["lambda"]     # asimmetria
                z = _skewt_quantile(alpha, eta, lam)
            else:
                raise ValueError("Parametri eta/lambda non trovati per la skewed-t")

        elif dist == "t":
            if "nu" in res.params:
                nu = res.params["nu"]
                # standardizzazione a varianza unitaria
                z = student_t.ppf(alpha, df=nu) * np.sqrt((nu - 2.0) / nu)
            else:
                raise ValueError("Parametro nu non trovato per la t-Student")

        elif dist == "normal":
            z = norm.ppf(alpha)

        else:
            raise ValueError(f"Distribuzione non supportata: {dist}")

        # 2) VaR dinamico: positivo come perdita potenziale
        var_t = -(mu_hat + z * cond_vol)

        # opzionale: evita piccoli valori negativi per effetto di mu_hat
        var_t = np.maximum(var_t, 0)

        var_series[f"VaR_GARCH_{int(lvl*100)}"] = var_t

    # 3) output
    var_df = pd.DataFrame(var_series, index=r.index)

    # attenzione: questa è la MEDIA del VaR dinamico, non "il VaR" in senso puro
    var_scalar = {
    lvl: var_df[f"VaR_GARCH_{int(lvl*100)}"].mean()
    for lvl in levels
}
    return var_scalar, var_df, res        

# ═══════════════════════════════════════════════════════════════════════════════
# Violazioni
# ═══════════════════════════════════════════════════════════════════════════════
def count_violations(r: pd.Series, var_value, label: str, level: float) -> dict:
    """
    Conta le violazioni del VaR (giorni in cui -r > VaR).
    var_value può essere uno scalare o una pd.Series allineata a r.
    """
    if isinstance(var_value, pd.Series):                #se VaR è una serie temporale va a confrontare ogni rendimento col suo VaR giornaliero
        violations = (-r > var_value).reindex(r.index).fillna(False) #codice di allineamento indici temporali e riempimento
    else:
        violations = (-r > var_value) #caso VaR = scalare, confronta con soglia fissa (storico, parametrico)

    n_viol    = violations.sum()
    n_obs     = len(r)
    pct_viol  = n_viol / n_obs  #frequenza osservata delle violazioni
    expected  = (1 - level)     #frequenza teorica attesa

    return {
        "modello"          : label,
        "livello"          : f"{int(level*100)}%",
        "n_osservazioni"   : n_obs,
        "n_violazioni"     : n_viol,
        "freq_violazioni"  : f"{pct_viol:.4%}",
        "freq_attesa"      : f"{expected:.4%}",
        "coverage_ok"      : abs(pct_viol - expected) < 0.01   # tolleranza 1%
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Grafici
# ═══════════════════════════════════════════════════════════════════════════════
def plot_var_comparison(r: pd.Series,
                        hist_var: dict,
                        norm_var: dict,
                        garch_df: pd.DataFrame):
    """
    Due pannelli (95% e 99%):
      - rendimenti vs VaR storico (linea orizzontale)
      - rendimenti vs VaR normale (linea orizzontale)
      - rendimenti vs VaR GARCH   (linea dinamica)
      - violazioni GARCH evidenziate come scatter rossi
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    colors = {"storico": "green", "normale": "orange", "GARCH": "red"}

    for ax, lvl in zip(axes, LEVELS):
        pct = int(lvl * 100)
        col = f"VaR_GARCH_{pct}"

        # Rendimenti
        ax.plot(r.index, r.values, color="steelblue", alpha=0.5,
                linewidth=0.7, label="Rendimenti SPY")

        # VaR statici
        ax.axhline(-hist_var[lvl], color=colors["storico"],
                   linestyle="--", linewidth=1.2,
                   label=f"VaR Storico {pct}% = {hist_var[lvl]:.4%}")
        ax.axhline(-norm_var[lvl], color=colors["normale"],
                   linestyle="-.", linewidth=1.2,
                   label=f"VaR Normale {pct}% = {norm_var[lvl]:.4%}")

        # VaR GARCH dinamico
        garch_series = garch_df[col].reindex(r.index)
        ax.plot(garch_series.index, -garch_series.values,
                color=colors["GARCH"], linewidth=1.0,
                label=f"VaR GARCH {pct}% (dinamico)")

        # Violazioni GARCH
        violations = r.index[(-r > garch_series).fillna(False)]
        ax.scatter(violations, r.loc[violations],
                   color="darkred", s=10, zorder=5, label=f"Violazioni GARCH ({len(violations)})")

        ax.set_title(f"SPY – VaR In-Sample al {pct}%", fontweight="bold")
        ax.set_ylabel("Log-Return")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, alpha=0.3)

    axes[1].set_xlabel("Data")
    fig.suptitle("Confronto VaR In-Sample: Storico vs Normale vs GARCH", fontsize=13)
    fig.tight_layout()
    path = f"{OUT_FIGURES}/3b_var_insample_{ASSET}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Salvato: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    _setup_dirs()
    r = _load_returns()

    print(f"Asset       : {ASSET}")
    print(f"Periodo     : {r.index.min().date()} → {r.index.max().date()}")
    print(f"Osservazioni: {len(r)}\n")

    # ── Calcolo VaR ──────────────────────────────────────────────────────────
    print("[1] VaR Storico...")
    hist_var = var_historical(r, LEVELS)
    for lvl, v in hist_var.items():
        print(f"  VaR Storico {int(lvl*100)}%: {v:.4%}")

    print("\n[2] VaR Parametrico Normale...")
    norm_var = var_parametric_normal(r, LEVELS)
    for lvl, v in norm_var.items():
        print(f"  VaR Normale {int(lvl*100)}%: {v:.4%}")

    print(f"\n[3] VaR GARCH (dist={BEST_DIST})...")
    garch_scalar, garch_df, garch_res = var_garch(r, LEVELS, dist=BEST_DIST)
    for lvl, v in garch_scalar.items():
        print(f"  VaR GARCH medio {int(lvl*100)}%: {v:.4%}")
    print("\nParametri GARCH stimati:")
    print(garch_res.params.round(6))

    # ── Violazioni ────────────────────────────────────────────────────────────
    print("\n[4] Conteggio violazioni in-sample...")
    rows = []
    for lvl in LEVELS:
        pct = int(lvl * 100)
        rows.append(count_violations(r,  hist_var[lvl],             f"Storico",  lvl))
        rows.append(count_violations(r,  norm_var[lvl],             f"Normale",  lvl))
        rows.append(count_violations(r,  garch_df[f"VaR_GARCH_{pct}"], f"GARCH", lvl))

    viol_df = pd.DataFrame(rows)
    print(viol_df.to_string(index=False))
    viol_df.to_csv(f"{OUT_TABLES}/3b_var_violations_insample_{ASSET}.csv", index=False)
    print(f"\n  Salvato: {OUT_TABLES}/3b_var_violations_insample_{ASSET}.csv")

    # ── Salvataggio serie VaR ─────────────────────────────────────────────────
    # Scalari in un CSV separato per leggibilità
    scalars = []
    for lvl in LEVELS:
        pct = int(lvl * 100)
        scalars.append({"metodo": "Storico",  "livello": f"{pct}%", "VaR": hist_var[lvl]})
        scalars.append({"metodo": "Normale",  "livello": f"{pct}%", "VaR": norm_var[lvl]})
        scalars.append({"metodo": "GARCH",    "livello": f"{pct}%", "VaR": garch_scalar[lvl]})
    pd.DataFrame(scalars).to_csv(
        f"{OUT_TABLES}/3b_var_summary_insample_{ASSET}.csv", index=False)

    # Serie temporali GARCH
    garch_df.to_csv(f"{OUT_TABLES}/3b_var_garch_series_{ASSET}.csv")
    print(f"  Salvato: {OUT_TABLES}/3b_var_garch_series_{ASSET}.csv")

    # ── Grafico ───────────────────────────────────────────────────────────────
    print("\n[5] Grafici...")
    plot_var_comparison(r, hist_var, norm_var, garch_df)


if __name__ == "__main__":
    main()