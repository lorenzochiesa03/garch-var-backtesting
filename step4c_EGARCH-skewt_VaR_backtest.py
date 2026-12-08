"""
step4c_backtest_egarch.py
========================
Backtesting rolling del VaR con EGARCH(1,1)-SkewT su SPY.

L'EGARCH modella il logaritmo della varianza condizionata, garantendo
positività senza vincoli sui parametri. Aggiunge rispetto al GJR-GARCH:
  - dinamica più flessibile della volatilità (log-varianza)
  - leverage effect catturato dal termine o=1 (parametro theta/alpha)
La distribuzione Skewed Student-t (skewstudent) aggiunge l'asimmetria
rispetto alla t simmetrica usata nei modelli precedenti.

Parametri chiave nel sommario:
  eta    = gradi di libertà (code pesanti, come nu nella t)
  lambda = parametro di asimmetria (lambda≠0 → distribuzione asimmetrica)

Scopo:
  - Test di Kupiec (terzo modello: EGARCH-SkewT)
  - Selezione del modello migliore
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
def rolling_egarch_skewt_var_backtest(
    returns        : pd.Series,
    alphas         : list,
    initial_window : int,
    refit_every    : int = REFIT_EVERY,
    progress_every : int = PROGRESS_EVERY,
) -> pd.DataFrame:
    """
    Procedura rolling per il backtesting del VaR EGARCH(1,1)-SkewT.

    Specifica del modello:
      vol="EGARCH", p=1, o=1, q=1, dist="skewstudent"
      log(σ²_t) = ω + α·(|z_{t-1}| - E|z|) + θ·z_{t-1} + β·log(σ²_{t-1})
      dove z_{t-1} = ε_{t-1}/σ_{t-1} (residuo standardizzato).
      Il termine θ (o=1) cattura il leverage effect in modo asimmetrico.

    Note implementative:
      - starting_values=last_params nel refit migliora la stabilità
        numerica dell'EGARCH, che ha una superficie di likelihood più
        complessa rispetto al GARCH standard.
      - mean='Constant': coerente con gli step precedenti.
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
    print(f"  Rolling EGARCH(1,1)-SkewT VaR backtest — {ASSET}")
    print(f"  Osservazioni totali : {len(r)}")
    print(f"  Finestra iniziale   : {initial_window}")
    print(f"  Step out-of-sample  : {total_steps}")
    print(f"  Refit ogni          : {refit_every} step")
    print(f"{'─'*55}\n")

    for i in range(initial_window, len(r)):
        step_num  = i - initial_window + 1
        train_pct = 100 * r.iloc[:i]

        model_step = arch_model(
            train_pct,
            mean="Constant",
            vol="EGARCH",
            p=1, o=1, q=1,
            dist="skewstudent"
        )

        # ── Refit o fix ───────────────────────────────────────────────────────
        do_refit = (i == initial_window) or ((i - initial_window) % refit_every == 0)

        if do_refit:
            try:
                # starting_values=last_params: warm start per stabilità numerica
                # (superficie di likelihood EGARCH più complessa del GARCH base)
                fit_kwargs = {"disp": "off"}
                if last_params is not None:
                    fit_kwargs["starting_values"] = last_params
                fitted      = model_step.fit(**fit_kwargs)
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
                label=f"VaR EGARCH-SkewT {level}% (rolling)")

        viol_idx = df.index[df[col_viol] == 1]
        ax.scatter(viol_idx, df.loc[viol_idx, "ret"],
                   color="darkred", s=12, zorder=5,
                   label=f"Violazioni ({len(viol_idx)})")

        ax.set_title(f"EGARCH(1,1)-SkewT — VaR Rolling {level}% — {ASSET}",
                     fontweight="bold")
        ax.set_ylabel("Log-Return")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, alpha=0.3)

    axes[1].set_xlabel("Data")
    fig.suptitle("Backtesting VaR Rolling — EGARCH(1,1)-SkewT", fontsize=13)
    fig.tight_layout()
    path = f"{OUT_FIGURES}/4c_backtest_egarch_skewt_{ASSET}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Salvato: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Sommario
# ═══════════════════════════════════════════════════════════════════════════════
def print_summary(results: pd.DataFrame, backtest_df: pd.DataFrame):
    print("\n" + "═" * 55)
    print("  SOMMARIO BACKTESTING — EGARCH(1,1)-SkewT")
    print("═" * 55)

    # Parametri chiave della distribuzione (medi sul periodo rolling)
    if "eta_hat" in backtest_df.columns:
        eta_mean = backtest_df["eta_hat"].mean()
        print(f"\n  Eta medio (gradi di libertà) : {eta_mean:.4f}")
        print(f"  → Code pesanti rispetto alla normale (eta < 30 è tipico).")

    if "lambda_hat" in backtest_df.columns:
        lam_mean = backtest_df["lambda_hat"].mean()
        print(f"  Lambda medio (asimmetria)    : {lam_mean:.4f}")
        if lam_mean < 0:
            print(f"  → Lambda < 0: coda sinistra più pesante (asimmetria negativa,")
            print(f"    tipica dei mercati azionari — perdite estreme più frequenti).")
        elif lam_mean > 0:
            print(f"  → Lambda > 0: coda destra più pesante.")
        else:
            print(f"  → Lambda ≈ 0: distribuzione quasi simmetrica.")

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
            print(f"    → H0 RIFIUTATA: il modello non è ben calibrato.")
        else:
            print(f"    → H0 non rifiutata: copertura accettabile. ✅")

    print("\n  → EGARCH-SkewT selezionato come modello finale.")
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
    backtest_df = rolling_egarch_skewt_var_backtest(
        returns        = r,
        alphas         = ALPHAS,
        initial_window = INITIAL_WINDOW,
        refit_every    = REFIT_EVERY,
        progress_every = PROGRESS_EVERY,
    )
    backtest_df.to_csv(f"{OUT_TABLES}/4c_egarch_skewt_var_forecasts_{ASSET}.csv")
    print(f"\n  Salvato: {OUT_TABLES}/4c_egarch_skewt_var_forecasts_{ASSET}.csv")

    # ── Kupiec ────────────────────────────────────────────────────────────────
    rows = []
    n    = len(backtest_df)

    for alpha in ALPHAS:
        level      = int((1 - alpha) * 100)
        violations = int(backtest_df[f"violation_{level}"].sum())
        lr, pval, vrate = kupiec_test(violations, n, alpha)
        rows.append({
            "asset"               : ASSET,
            "model"               : "EGARCH(1,1)-SkewT",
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
    results.to_csv(f"{OUT_TABLES}/4c_egarch_skewt_kupiec_{ASSET}.csv", index=False)
    print(f"  Salvato: {OUT_TABLES}/4c_egarch_skewt_kupiec_{ASSET}.csv")

    # ── Grafico ───────────────────────────────────────────────────────────────
    plot_backtest(backtest_df)

    # ── Sommario ──────────────────────────────────────────────────────────────
    print_summary(results, backtest_df)


if __name__ == "__main__":
    main()