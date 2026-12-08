"""
step4b_backtest_gjr_garch_skewt.py
===================================
Backtesting rolling del VaR con GJR-GARCH(1,1)-SkewT su SPY.
Procedura identica allo outdated_backtest_gjr_garch.py (GJR-GARCH-t),
con l'unica differenza nella distribuzione degli errori:
  - outdated  : dist="t"           → Student-t simmetrica
  - step4b : dist="skewstudent" → Student-t asimmetrica

Questo permette di isolare l'effetto della distribuzione
mantenendo invariata la specificazione della volatilità (GJR-GARCH).

Il GJR-GARCH estende il GARCH base aggiungendo il termine gamma (o=1),
che cattura l'effetto asimmetrico degli shock negativi sulla volatilità
(leverage effect): shock negativi aumentano la volatilità più di quelli
positivi della stessa dimensione.

Scopo:
  - Test di Kupiec (GJR-GARCH-SkewT)
  - Confronto modelli (distribuzione t vs skewt a parità di volatilità)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2
from arch import arch_model
from arch.univariate.distribution import SkewStudent

# ── Configurazione ────────────────────────────────────────────────────────────
ASSET          = "SPY"
ALPHAS         = [0.01, 0.05]
INITIAL_WINDOW = 1500
REFIT_EVERY    = 5                 # compromesso accuratezza / velocità computazionale
PROGRESS_EVERY = 50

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


# ═══════════════════════════════════════════════════════════════════════════════
# Quantile Skewed Student-t
# ═══════════════════════════════════════════════════════════════════════════════
def standardized_skew_t_quantile(alpha: float, nu: float, lam: float) -> float:
    """
    Quantile della Skewed Student-t standardizzata usata internamente da arch.
    arch normalizza la distribuzione a media 0 e varianza 1, quindi il
    quantile restituito da SkewStudent().ppf è già sulla scala corretta
    della volatilità condizionata — non serve alcun riscalaggio aggiuntivo.

    Parameters
    ----------
    alpha : livello di significatività (es. 0.01 per VaR 99%)
    nu    : gradi di libertà (code pesanti)
    lam   : parametro di asimmetria, range tipico (-1, 1)
            lam < 0 → coda sinistra più pesante (tipico per equity)
    """
    dist = SkewStudent()
    return dist.ppf(alpha, [nu, lam])


# ═══════════════════════════════════════════════════════════════════════════════
# Test di Kupiec
# ═══════════════════════════════════════════════════════════════════════════════
def kupiec_test(violations: int, n: int, alpha: float) -> tuple[float, float, float]:
    """
    Likelihood Ratio test di Kupiec (unconditional coverage).
    H0: frequenza di violazioni = alpha.
    """
    if n <= 0:
        return np.nan, np.nan, np.nan

    x       = violations
    pi_hat  = np.clip(x / n,  1e-12, 1 - 1e-12)
    alpha_c = np.clip(alpha,  1e-12, 1 - 1e-12)

    lr_uc = -2.0 * (
        (n - x) * np.log((1 - alpha_c) / (1 - pi_hat)) +
        x       * np.log(alpha_c / pi_hat)
    )
    return lr_uc, 1 - chi2.cdf(lr_uc, df=1), x / n


# ═══════════════════════════════════════════════════════════════════════════════
# Rolling backtest
# ═══════════════════════════════════════════════════════════════════════════════
def rolling_gjr_garch_skewt_var_backtest(
    returns        : pd.Series,
    alphas         : list,
    initial_window : int,
    refit_every    : int = REFIT_EVERY,
    progress_every : int = PROGRESS_EVERY,
) -> pd.DataFrame:
    """
    Procedura rolling per il backtesting del VaR GJR-GARCH(1,1)-SkewT.
    Identica al GJR-GARCH-t, cambia solo dist='skewstudent' e il calcolo
    del quantile che usa eta (gradi di libertà) e lambda (asimmetria).

    Specifica del modello:
      vol="Garch", p=1, o=1, q=1, dist="skewstudent"
      Il parametro o=1 attiva il termine gamma (GJR):
        σ²_t = ω + α·ε²_{t-1} + γ·ε²_{t-1}·I_{t-1} + β·σ²_{t-1}
      dove I_{t-1}=1 se ε_{t-1}<0 (shock negativo).
    """
    r = returns.dropna().copy()

    if len(r) <= initial_window:
        raise ValueError(
            f"Osservazioni insufficienti: {len(r)} <= INITIAL_WINDOW={initial_window}"
        )

    total_steps  = len(r) - initial_window
    forecasts    = []
    last_params  = None
    refit_count  = 0
    refit_failed = 0

    print(f"{'─'*55}")
    print(f"  Rolling GJR-GARCH(1,1)-SkewT VaR backtest — {ASSET}")
    print(f"  Osservazioni totali : {len(r)}")
    print(f"  Finestra iniziale   : {initial_window}")
    print(f"  Step out-of-sample  : {total_steps}")
    print(f"  Refit ogni          : {refit_every} step")
    print(f"{'─'*55}\n")

    for i in range(initial_window, len(r)):
        step_num  = i - initial_window + 1
        train_pct = 100 * r.iloc[:i]

        # GJR-GARCH: vol="Garch" con o=1 (termine asimmetrico gamma)
        model_step = arch_model(
            train_pct,
            mean="Constant",
            vol="Garch",
            p=1, o=1, q=1,
            dist="skewstudent"     # unica differenza rispetto al GJR-GARCH-t
        )

        # ── Refit o fix ───────────────────────────────────────────────────────
        do_refit = (i == initial_window) or ((i - initial_window) % refit_every == 0)

        if do_refit:
            try:
                fitted      = model_step.fit(disp="off")
                last_params = fitted.params
                refit_count += 1
            except Exception as e:
                refit_failed += 1
                print(f"  ⚠️  Refit fallito allo step {step_num}: {e}")
                if last_params is None:
                    continue

        if last_params is None:
            continue

        # ── Forecast ──────────────────────────────────────────────────────────
        try:
            res_step  = model_step.fix(last_params)
            fcast     = res_step.forecast(horizon=1, reindex=False)

            mu_hat    = res_step.params.get("Const", 0.0) / 100.0
            sigma_hat = np.sqrt(fcast.variance.values[-1, 0]) / 100.0
            eta       = res_step.params["eta"]
            lam       = res_step.params["lambda"]

            row = {
                "date"      : r.index[i],
                "ret"       : r.iloc[i],
                "mu_hat"    : mu_hat,
                "sigma_hat" : sigma_hat,
                "eta_hat"   : eta,
                "lambda_hat": lam,
            }

            for pname, pval in res_step.params.items():
                row[f"param_{pname}"] = pval

            for alpha in alphas:
                q_alpha = standardized_skew_t_quantile(alpha, eta, lam)
                var_t   = -(mu_hat + q_alpha * sigma_hat)
                level   = int((1 - alpha) * 100)
                row[f"VaR_{level}"]       = var_t
                row[f"violation_{level}"] = int(r.iloc[i] < -var_t)

            forecasts.append(row)

        except Exception as e:
            print(f"  ⚠️  Forecast fallito allo step {step_num}: {e}")
            continue

        if step_num % progress_every == 0 or step_num == total_steps:
            print(f"  Step {step_num:>4}/{total_steps} — {r.index[i].date()}")

    if not forecasts:
        raise ValueError("Nessun forecast prodotto. Controllare i dati e i parametri.")

    print(f"\n  Refit eseguiti   : {refit_count}")
    if refit_failed > 0:
        print(f"  ⚠️  Refit falliti : {refit_failed} ({refit_failed/refit_count:.1%})")

    return pd.DataFrame(forecasts).set_index("date")


# ═══════════════════════════════════════════════════════════════════════════════
# Grafico
# ═══════════════════════════════════════════════════════════════════════════════
def plot_backtest(df: pd.DataFrame):
    """Doppio pannello 95%/99% con scatter sulle violazioni."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    for ax, alpha in zip(axes, ALPHAS):
        level    = int((1 - alpha) * 100)
        col_var  = f"VaR_{level}"
        col_viol = f"violation_{level}"

        ax.plot(df.index, df["ret"],
                color="steelblue", alpha=0.5, linewidth=0.7,
                label="Rendimenti SPY")
        ax.plot(df.index, -df[col_var],
                color="red", linewidth=1.0,
                label=f"VaR GJR-GARCH-SkewT {level}% (rolling)")

        viol_idx = df.index[df[col_viol] == 1]
        ax.scatter(viol_idx, df.loc[viol_idx, "ret"],
                   color="darkred", s=12, zorder=5,
                   label=f"Violazioni ({len(viol_idx)})")

        ax.set_title(f"GJR-GARCH(1,1)-SkewT — VaR Rolling {level}% — {ASSET}",
                     fontweight="bold")
        ax.set_ylabel("Log-Return")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, alpha=0.3)

    axes[1].set_xlabel("Data")
    fig.suptitle("Backtesting VaR Rolling — GJR-GARCH(1,1)-SkewT", fontsize=13)
    fig.tight_layout()
    path = f"{OUT_FIGURES}/4b_backtest_gjr_garch_skewt_{ASSET}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Salvato: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Sommario
# ═══════════════════════════════════════════════════════════════════════════════
def print_summary(results: pd.DataFrame, backtest_df: pd.DataFrame):
    print("\n" + "═" * 55)
    print("  SOMMARIO BACKTESTING — GJR-GARCH(1,1)-SkewT")
    print("═" * 55)

    # Parametro gamma (leverage effect)
    gamma_col = [c for c in backtest_df.columns if "gamma" in c.lower()]
    if gamma_col:
        gamma_mean = backtest_df[gamma_col[0]].mean()
        print(f"\n  Gamma medio (leverage effect) : {gamma_mean:.6f}")
        if gamma_mean > 0:
            print("  → Gamma > 0: shock negativi aumentano la volatilità")
            print("    più di quelli positivi (leverage effect confermato).")

    # Parametri distribuzione skewt
    if "eta_hat" in backtest_df.columns:
        print(f"\n  Eta medio (gradi di libertà) : "
              f"{backtest_df['eta_hat'].mean():.4f}")
    if "lambda_hat" in backtest_df.columns:
        lam_mean = backtest_df["lambda_hat"].mean()
        print(f"  Lambda medio (asimmetria)    : {lam_mean:.4f}")
        if lam_mean < 0:
            print("  → Lambda < 0: coda sinistra più pesante (tipico equity).")

    for _, row in results.iterrows():
        level  = int((1 - row["alpha"]) * 100)
        reject = row["reject_H0"]
        print(f"\n  VaR {level}%")
        print(f"    Violazioni osservate : {int(row['violations'])} "
              f"({row['violation_rate']:.4%})")
        print(f"    Violazioni attese    : {row['expected_violations']:.1f} "
              f"({row['alpha']:.4%})")
        print(f"    Kupiec LR stat       : {row['kupiec_LR']:.4f}")
        print(f"    p-value              : {row['kupiec_pvalue']:.4f}")
        if reject:
            print(f"    → H0 RIFIUTATA: il modello sottostima il rischio.")
        else:
            print(f"    → H0 non rifiutata: copertura accettabile. ✅")

    print("═" * 55)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    _setup_dirs()
    r = _load_returns()

    print(f"Asset       : {ASSET}")
    print(f"Periodo     : {r.index.min().date()} → {r.index.max().date()}")
    print(f"Osservazioni: {len(r)}\n")

    # ── Rolling backtest ──────────────────────────────────────────────────────
    backtest_df = rolling_gjr_garch_skewt_var_backtest(
        returns        = r,
        alphas         = ALPHAS,
        initial_window = INITIAL_WINDOW,
        refit_every    = REFIT_EVERY,
        progress_every = PROGRESS_EVERY,
    )
    backtest_df.to_csv(f"{OUT_TABLES}/4b_gjr_garch_skewt_var_forecasts_{ASSET}.csv")
    print(f"\n  Salvato: {OUT_TABLES}/4b_gjr_garch_skewt_var_forecasts_{ASSET}.csv")

    # ── Kupiec ────────────────────────────────────────────────────────────────
    rows = []
    n    = len(backtest_df)

    for alpha in ALPHAS:
        level      = int((1 - alpha) * 100)
        violations = int(backtest_df[f"violation_{level}"].sum())
        lr, pval, vrate = kupiec_test(violations, n, alpha)
        rows.append({
            "asset"               : ASSET,
            "model"               : "GJR-GARCH(1,1)-SkewT",
            "alpha"               : alpha,
            "n_obs"               : n,
            "violations"          : violations,
            "expected_violations" : round(alpha * n, 1),
            "violation_rate"      : vrate,
            "kupiec_LR"           : lr,
            "kupiec_pvalue"       : pval,
            "reject_H0"           : pval < 0.05,
        })

    results = pd.DataFrame(rows)
    results.to_csv(f"{OUT_TABLES}/4b_gjr_garch_skewt_kupiec_{ASSET}.csv", index=False)
    print(f"  Salvato: {OUT_TABLES}/4b_gjr_garch_skewt_kupiec_{ASSET}.csv")

    # ── Grafico ───────────────────────────────────────────────────────────────
    plot_backtest(backtest_df)

    # ── Sommario ──────────────────────────────────────────────────────────────
    print_summary(results, backtest_df)


if __name__ == "__main__":
    main()