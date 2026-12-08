"""
step6_var_forecast.py
======================
Forecast del VaR giornaliero multi-step tramite simulation forecast di arch.

Il modello EGARCH(1,1)-SkewT viene stimato sull'INTERO dataset:
lo scopo non è la validazione out-of-sample (già fatta nel backtest),
ma produrre la migliore previsione possibile con tutte le informazioni
disponibili.

Come funziona:
  Per i modelli EGARCH, arch non supporta il forecast analitico multi-step
  quando horizon > 1. Per questo motivo si utilizza:

      res.forecast(method="simulation", horizon=H, simulations=N)

  Il package genera così molti possibili rendimenti futuri per ogni
  giorno h=1,...,H. Il VaR giornaliero al giorno h viene quindi calcolato
  come quantile empirico della distribuzione simulata del rendimento del
  solo giorno h:

      VaR_95,h = -Q_5%(r_h)
      VaR_99,h = -Q_1%(r_h)

In questo step si stima il VaR giornaliero previsto per ciascun orizzonte futuro.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from arch import arch_model

# ── Configurazione ────────────────────────────────────────────────────────────
ASSET           = "SPY"
HORIZON         = 10
LEVELS          = [0.95, 0.99]
NUM_SIMULATIONS = 10_000
SEED            = 42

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


def _future_dates(last_date: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    return pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=horizon,
        freq="B"
    )


def _extract_simulated_paths(sim_values, horizon: int) -> np.ndarray:
    """
    Estrae la matrice dei rendimenti simulati dal forecast di arch.

    Output atteso:
        array shape = (num_simulations, horizon)
    in scala percentuale.
    """
    arr = np.asarray(sim_values)
    print(f"  Shape raw simulations : {arr.shape}")

    # Tipicamente: (n_origins, simulations, horizon)
    if arr.ndim == 3:
        arr = arr[-1]   # ultima origin disponibile

    if arr.ndim != 2:
        raise ValueError(f"Shape inattesa: {arr.shape}")

    # se l'orizzonte è sulla prima dimensione, si traspon
    if arr.shape[1] != horizon and arr.shape[0] == horizon:
        arr = arr.T

    if arr.shape[1] != horizon:
        raise ValueError(
            f"Impossibile ricondurre a (n_sim, {horizon}). "
            f"Shape ottenuta: {arr.shape}"
        )

    print(f"  Shape finale          : {arr.shape}  (n_sim × horizon)")
    return arr


# ═══════════════════════════════════════════════════════════════════════════════
# Stima EGARCH-SkewT
# ═══════════════════════════════════════════════════════════════════════════════
def fit_egarch_skewt(r_pct: pd.Series):
    """
    Stima EGARCH(1,1)-SkewT sull'intero dataset.
    mean='Constant' per coerenza con il rolling backtest.
    """
    model = arch_model(
        r_pct,
        mean="Constant",
        vol="EGARCH",
        p=1, o=1, q=1,
        dist="skewstudent"
    )

    res = model.fit(disp="off")

    if res.convergence_flag != 0:
        print(f"  ⚠️  EGARCH non convergito (flag={res.convergence_flag})")

    print("\nParametri stimati (intero dataset):")
    for pname, pval in res.params.items():
        print(f"  {pname:<20}: {pval:.6f}")

    return res


# ═══════════════════════════════════════════════════════════════════════════════
# Calcolo VaR tramite simulation forecast di arch
# ═══════════════════════════════════════════════════════════════════════════════
def compute_var_forecast(res, horizon: int, levels: list,
                         n_sim: int, seed: int) -> pd.DataFrame:
    """
    Calcola il VaR giornaliero per ogni orizzonte h=1,...,horizon
    usando il simulation forecast di arch.

    Per ogni giorno h, il VaR è ottenuto come quantile empirico
    della distribuzione simulata dei rendimenti del giorno h.
    """
    np.random.seed(seed)

    fcast = res.forecast(
        horizon=horizon,
        method="simulation",
        simulations=n_sim,
        reindex=False,
        random_state=np.random.RandomState(seed)
        )

    sim_pct = _extract_simulated_paths(fcast.simulations.values, horizon)
    sim = sim_pct / 100.0   # ritorno in decimali

    rows = []
    for h in range(horizon):
        r_h = sim[:, h]

        row = {"step": h + 1, "vol_daily": np.std(r_h, ddof=1)}

        for lvl in levels:
            alpha = 1 - lvl
            q = np.percentile(r_h, alpha * 100)
            row[f"var_{int(lvl*100)}"] = max(-q, 0.0)

        rows.append(row)

    return pd.DataFrame(rows).set_index("step")


# ═══════════════════════════════════════════════════════════════════════════════
# Grafici
# ═══════════════════════════════════════════════════════════════════════════════
def plot_var_forecast(df: pd.DataFrame, future_dates: pd.DatetimeIndex):
    """
    Pannello 2×1:
      1. Volatilità giornaliera prevista
      2. VaR giornaliero al 95% e 99%
    """
    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True)

    # 1. Volatilità giornaliera
    axes[0].plot(
        future_dates, df["vol_daily"] * 100,
        marker="o", linewidth=2, color="steelblue"
    )
    axes[0].set_title("Volatilità giornaliera prevista", fontweight="bold")
    axes[0].set_ylabel("Volatilità (%)")
    axes[0].annotate(
        f"{df['vol_daily'].iloc[0]*100:.2f}%",
        xy=(future_dates[0], df["vol_daily"].iloc[0] * 100),
        xytext=(8, 4),
        textcoords="offset points",
        fontsize=8
    )
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # 2. VaR giornaliero
    colors = {95: "darkorange", 99: "red"}
    for lvl in LEVELS:
        col = f"var_{int(lvl*100)}"
        axes[1].plot(
            future_dates, df[col] * 100,
            marker="s",
            linewidth=1.5,
            color=colors[int(lvl*100)],
            label=f"VaR {int(lvl*100)}%"
        )

    axes[1].set_title("VaR giornaliero previsto", fontweight="bold")
    axes[1].set_ylabel("VaR (%)")
    axes[1].set_xlabel("Data")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    fig.suptitle(
        f"{ASSET} — Forecast VaR  |  EGARCH-SkewT  |  "
        f"orizzonte {HORIZON} giorni",
        fontsize=13
    )
    fig.tight_layout()
    path = f"{OUT_FIGURES}/6_var_forecast_{ASSET}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Salvato: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Sommario
# ═══════════════════════════════════════════════════════════════════════════════
def print_summary(df: pd.DataFrame, future_dates: pd.DatetimeIndex):
    print("\n" + "═" * 55)
    print("  SOMMARIO FORECAST VaR — EGARCH-SkewT")
    print("═" * 55)
    print(
        f"\n  {'h':<6} {'Data':<12} {'Vol (%)':<10} "
        + "  ".join(f"VaR {int(l*100)}%" for l in LEVELS)
    )
    print(f"  {'─'*53}")
    for h in df.index:
        row = df.loc[h]
        date = future_dates[h - 1].date()
        line = f"  {h:<6} {str(date):<12} {row['vol_daily']*100:<10.4f}"
        for lvl in LEVELS:
            line += f" {row[f'var_{int(lvl*100)}']*100:>8.4f}%"
        print(line)
    print("\n" + "═" * 55)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    _setup_dirs()
    r = _load_returns()
    r_pct = r * 100.0

    print(f"Asset        : {ASSET}")
    print(f"Periodo      : {r.index[0].date()} → {r.index[-1].date()}")
    print(f"Osservazioni : {len(r)}")
    print(f"Orizzonte    : {HORIZON} giorni lavorativi")
    print(f"Simulazioni  : {NUM_SIMULATIONS:,}")
    print(f"Seed         : {SEED}")

    # ── Stima modello ─────────────────────────────────────────────────────────
    print("\n[1] Stima EGARCH-SkewT sull'intero dataset...")
    res = fit_egarch_skewt(r_pct)

    # ── Forecast VaR ──────────────────────────────────────────────────────────
    print("\n[2] Calcolo VaR giornaliero tramite simulation forecast di arch...")
    forecast_df = compute_var_forecast(
        res, HORIZON, LEVELS, NUM_SIMULATIONS, SEED
    )
    future_dates = _future_dates(r.index[-1], HORIZON)

    # Salvataggio
    out_df = forecast_df.copy()
    out_df.index = future_dates
    out_df.to_csv(f"{OUT_TABLES}/6_var_forecast_{ASSET}.csv")
    print(f"  Salvato: {OUT_TABLES}/6_var_forecast_{ASSET}.csv")

    # ── Grafici ───────────────────────────────────────────────────────────────
    print("\n[3] Grafici...")
    plot_var_forecast(forecast_df, future_dates)

    # ── Sommario ──────────────────────────────────────────────────────────────
    print_summary(forecast_df, future_dates)


if __name__ == "__main__":
    main()