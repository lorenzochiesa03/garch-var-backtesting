"""
step4a_backtest_garch_skewt.py
==============================
Backtesting rolling del VaR con GARCH(1,1)-SkewT su SPY.
Procedura identica allo step6_backtest_garch.py (GARCH-t),
con l'unica differenza nella distribuzione degli errori:
  - step6  : dist="t"        → Student-t simmetrica
  - step6b : dist="skewstudent" → Student-t asimmetrica

Questo permette di isolare l'effetto della distribuzione
mantenendo invariata la specificazione della volatilità (GARCH).

Scopo:
  - Test di Kupiec (GARCH-SkewT)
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
def rolling_garch_skewt_var_backtest(
    returns        : pd.Series,
    alphas         : list,     #non è livello di confidenza del VaR 95% o 99%, ma la probabilità di violazione (0,05, 0,01)
    initial_window : int,
    refit_every    : int = REFIT_EVERY,
    progress_every : int = PROGRESS_EVERY,
) -> pd.DataFrame:
    """
    Procedura rolling per il backtesting del VaR GARCH(1,1)-SkewT.
    Identica al GARCH-t (in outdated), cambia solo dist='skewstudent' e il calcolo
    del quantile che usa eta (gradi di libertà) e lambda (asimmetria).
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
    print(f"  Rolling GARCH(1,1)-SkewT VaR backtest — {ASSET}")
    print(f"  Osservazioni totali : {len(r)}")
    print(f"  Finestra iniziale   : {initial_window}")
    print(f"  Step out-of-sample  : {total_steps}")
    print(f"  Refit ogni          : {refit_every} step")
    print(f"{'─'*55}\n")

    #inizio backstep one-step ahead
    for i in range(initial_window, len(r)):     #per ogni istante i train set (dati da 0 a i-1), forecast del rischio del giorno i 
        step_num  = i - initial_window + 1
        train_pct = 100 * r.iloc[:i] #esclde dal train il rendimento del giorno che voglio prevedere

        model_step = arch_model(
            train_pct,
            mean="Constant",
            vol="Garch",
            p=1, q=1,
            dist="skewstudent"     # unica differenza rispetto al GARCH-t
        )

        # ── Refit o fix ───────────────────────────────────────────────────────
        do_refit = (i == initial_window) or ((i - initial_window) % refit_every == 0)   #decide se allo step si rifitta il modello o si riusano i parametri precedenti

        if do_refit: #al momento del refit: stima il modello sui dati fino a i-1, salva paremtri stimati (alla fine incrementa il contatore)
            try:
                fitted      = model_step.fit(disp="off")
                last_params = fitted.params   #li salva per usarli negli step successivi prima del prossimo refit
                refit_count += 1
            except Exception as e:  #gestione errori
                refit_failed += 1
                print(f"  ⚠️  Refit fallito allo step {step_num}: {e}")
                if last_params is None:
                    continue

        if last_params is None:
            continue

        # ── Forecast ──────────────────────────────────────────────────────────
        try:
            res_step  = model_step.fix(last_params)                     #uso i parametri stimati per aggiornare il forecast
            fcast     = res_step.forecast(horizon=1, reindex=False)     #forecast one-step ahead, prevede la varianza condizionata del giorno successivo  

            mu_hat    = res_step.params.get("Const", 0.0) / 100.0
            sigma_hat = np.sqrt(fcast.variance.values[-1, 0]) / 100.0
            eta       = res_step.params["eta"]
            lam       = res_step.params["lambda"]

            #costruzione riga di output
            row = {
                "date"      : r.index[i],
                "ret"       : r.iloc[i],
                "mu_hat"    : mu_hat,
                "sigma_hat" : sigma_hat,
                "eta_hat"   : eta,
                "lambda_hat": lam,
            }

            for pname, pval in res_step.params.items():   #salvataggio parametri del modello
                row[f"param_{pname}"] = pval

            #parte di loop sul VaR, prendendo le stime del modello forecastato
            for alpha in alphas:
                q_alpha = standardized_skew_t_quantile(alpha, eta, lam)
                var_t   = -(mu_hat + q_alpha * sigma_hat)    #fprmula VaR forecastato
                level   = int((1 - alpha) * 100)
                row[f"VaR_{level}"]       = var_t
                row[f"violation_{level}"] = int(r.iloc[i] < -var_t)  #indicatore di violazione

            forecasts.append(row)

        except Exception as e:
            print(f"  ⚠️  Forecast fallito allo step {step_num}: {e}")
            continue

        #parte di avanzamento da stampare a schermo 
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
                label=f"VaR GARCH-SkewT {level}% (rolling)")

        viol_idx = df.index[df[col_viol] == 1]
        ax.scatter(viol_idx, df.loc[viol_idx, "ret"],
                   color="darkred", s=12, zorder=5,
                   label=f"Violazioni ({len(viol_idx)})")

        ax.set_title(f"GARCH(1,1)-SkewT — VaR Rolling {level}% — {ASSET}",
                     fontweight="bold")
        ax.set_ylabel("Log-Return")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, alpha=0.3)

    axes[1].set_xlabel("Data")
    fig.suptitle("Backtesting VaR Rolling — GARCH(1,1)-SkewT", fontsize=13)
    fig.tight_layout()
    path = f"{OUT_FIGURES}/4a_backtest_garch_skewt_{ASSET}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Salvato: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Sommario
# ═══════════════════════════════════════════════════════════════════════════════
def print_summary(results: pd.DataFrame, backtest_df: pd.DataFrame):
    print("\n" + "═" * 55)
    print("  SOMMARIO BACKTESTING — GARCH(1,1)-SkewT")
    print("═" * 55)

    # Parametri chiave della distribuzione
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
    backtest_df = rolling_garch_skewt_var_backtest(
        returns        = r,
        alphas         = ALPHAS,
        initial_window = INITIAL_WINDOW,
        refit_every    = REFIT_EVERY,
        progress_every = PROGRESS_EVERY,
    )
    backtest_df.to_csv(f"{OUT_TABLES}/4a_garch_skewt_var_forecasts_{ASSET}.csv")
    print(f"\n  Salvato: {OUT_TABLES}/4a_garch_skewt_var_forecasts_{ASSET}.csv")

    # ── Kupiec ────────────────────────────────────────────────────────────────
    rows = []
    n    = len(backtest_df)

    #Applico Kupiec al backtest effettuato
    for alpha in ALPHAS:
        level      = int((1 - alpha) * 100)
        violations = int(backtest_df[f"violation_{level}"].sum())
        lr, pval, vrate = kupiec_test(violations, n, alpha)
        rows.append({
            "asset"               : ASSET,
            "model"               : "GARCH(1,1)-SkewT",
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
    results.to_csv(f"{OUT_TABLES}/4a_garch_skewt_kupiec_{ASSET}.csv", index=False)
    print(f"  Salvato: {OUT_TABLES}/4a_garch_skewt_kupiec_{ASSET}.csv")

    # ── Grafico ───────────────────────────────────────────────────────────────
    plot_backtest(backtest_df)

    # ── Sommario ──────────────────────────────────────────────────────────────
    print_summary(results, backtest_df)


if __name__ == "__main__":
    main()