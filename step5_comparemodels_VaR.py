"""
step5_model_comparison.py
=========================
Confronto finale tra i tre modelli di volatilità, tutti con
distribuzione Skewed Student-t per confrontabilità diretta:
  - GARCH(1,1)-SkewT
  - GJR-GARCH(1,1)-SkewT
  - EGARCH(1,1)-SkewT

Usando la stessa distribuzione per tutti e tre i modelli,
il confronto isola esclusivamente l'effetto della specificazione
della volatilità (simmetrica, asimmetrica GJR, log-varianza EGARCH).

Produce:
  - Tabella pivot Kupiec (modelli × livelli)
  - Statistiche descrittive del VaR rolling per ogni modello
  - Tabella violation rate vs atteso
  - Grafico congiunto VaR 99% e 95% (doppio pannello)
  - Grafico differenze tra modelli nel tempo
  - Sommario testuale con selezione del modello migliore
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ── Configurazione ────────────────────────────────────────────────────────────
ASSET  = "SPY"
ALPHAS = [0.01, 0.05]

# Dizionario modello → prefisso numerico del file
MODELS = {
    "GARCH-SkewT"      : "4a",
    "GJR-GARCH-SkewT"  : "4b",
    "EGARCH-SkewT"     : "4c",
}

MODEL_COLORS = {
    "GARCH-SkewT"      : "red",
    "GJR-GARCH-SkewT"  : "orange",
    "EGARCH-SkewT"     : "purple",
}

OUT_TABLES  = "outputs/tables"
OUT_FIGURES = "outputs/figures"


# ── Utilità ───────────────────────────────────────────────────────────────────
def _setup_dirs():
    os.makedirs(OUT_TABLES,  exist_ok=True)
    os.makedirs(OUT_FIGURES, exist_ok=True)


def _kupiec_path(step: str, model_key: str) -> str:
    suffixes = {
        "GARCH-SkewT"      : "garch_skewt_kupiec",
        "GJR-GARCH-SkewT"  : "gjr_garch_skewt_kupiec",
        "EGARCH-SkewT"     : "egarch_skewt_kupiec",
    }
    return f"{OUT_TABLES}/{step}_{suffixes[model_key]}_{ASSET}.csv"


def _forecast_path(step: str, model_key: str) -> str:
    suffixes = {
        "GARCH-SkewT"      : "garch_skewt_var_forecasts",
        "GJR-GARCH-SkewT"  : "gjr_garch_skewt_var_forecasts",
        "EGARCH-SkewT"     : "egarch_skewt_var_forecasts",
    }
    return f"{OUT_TABLES}/{step}_{suffixes[model_key]}_{ASSET}.csv"


def _load_kupiec(models: dict) -> pd.DataFrame:
    dfs = []
    for name, step in models.items():
        path = _kupiec_path(step, name)
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["model"] = name
            dfs.append(df)
        else:
            print(f"  ⚠️  File Kupiec non trovato: {path}")
    if not dfs:
        raise FileNotFoundError(
            "Nessun file Kupiec trovato. Eseguire prima gli step 6b, 7b, 8.")
    return pd.concat(dfs, ignore_index=True)


def _load_forecasts(models: dict) -> dict[str, pd.DataFrame]:
    out = {}
    for name, step in models.items():
        path = _forecast_path(step, name)
        if os.path.exists(path):
            out[name] = pd.read_csv(path, index_col=0, parse_dates=True)
        else:
            print(f"  ⚠️  File forecast non trovato: {path}")
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# Tabelle di confronto
# ═══════════════════════════════════════════════════════════════════════════════
def build_kupiec_pivot(kupiec_df: pd.DataFrame) -> pd.DataFrame:
    """
    Tabella pivot: modelli in riga, livelli (95%/99%) in colonna.
    Per ogni cella: violation_rate | p-value | reject_H0
    """
    rows = []
    for model in kupiec_df["model"].unique():
        sub = kupiec_df[kupiec_df["model"] == model]
        row = {"model": model}
        for _, r in sub.iterrows():
            level = int((1 - r["alpha"]) * 100)
            row[f"viol_rate_{level}"] = f"{r['violation_rate']:.4%}"
            row[f"expected_{level}"]  = f"{r['alpha']:.4%}"
            row[f"kupiec_p_{level}"]  = f"{r['kupiec_pvalue']:.4f}"
            row[f"reject_{level}"]    = r["kupiec_pvalue"] < 0.05
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def build_var_stats(forecasts: dict) -> pd.DataFrame:
    """
    Statistiche descrittive del VaR rolling per ogni modello e livello.
    Mostra quanto ogni modello reagisce agli shock nel tempo.
    """
    rows = []
    for name, df in forecasts.items():
        for alpha in ALPHAS:
            level = int((1 - alpha) * 100)
            col   = f"VaR_{level}"
            if col not in df.columns:
                continue
            s = df[col]
            rows.append({
                "model"  : name,
                "livello": f"{level}%",
                "media"  : s.mean(),
                "std"    : s.std(),
                "min"    : s.min(),
                "max"    : s.max(),
            })
    return pd.DataFrame(rows).set_index(["model", "livello"]).round(6)


def build_violation_table(kupiec_df: pd.DataFrame) -> pd.DataFrame:
    """
    Tabella violation rate side-by-side con il tasso atteso.
    """
    rows = []
    for _, r in kupiec_df.iterrows():
        level = int((1 - r["alpha"]) * 100)
        rows.append({
            "model"          : r["model"],
            "livello"        : f"{level}%",
            "n_violazioni"   : int(r["violations"]),
            "freq_osservata" : f"{r['violation_rate']:.4%}",
            "freq_attesa"    : f"{r['alpha']:.4%}",
            "kupiec_pvalue"  : f"{r['kupiec_pvalue']:.4f}",
            "calibrato"      : "✅" if r["kupiec_pvalue"] >= 0.05 else "❌",
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# Grafici
# ═══════════════════════════════════════════════════════════════════════════════
def plot_var_comparison(forecasts: dict):
    """
    Doppio pannello (99% e 95%): rendimenti + VaR rolling dei tre modelli.
    """
    fig, axes = plt.subplots(2, 1, figsize=(15, 11), sharex=True)

    for ax, alpha in zip(axes, ALPHAS):
        level = int((1 - alpha) * 100)
        col   = f"VaR_{level}"

        first_df = next(iter(forecasts.values()))
        ax.plot(first_df.index, first_df["ret"],
                color="lightgray", alpha=0.8, linewidth=0.6,
                label="Rendimenti SPY", zorder=1)

        for name, df in forecasts.items():
            if col in df.columns:
                ax.plot(df.index, -df[col],
                        color=MODEL_COLORS[name], linewidth=1.0,
                        label=f"VaR {level}% {name}", zorder=2)

        ax.set_title(f"Confronto VaR {level}% Rolling — {ASSET}",
                     fontweight="bold")
        ax.set_ylabel("Log-Return")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, alpha=0.3)

    axes[1].set_xlabel("Data")
    fig.suptitle("Confronto Modelli SkewT — VaR Out-of-Sample Rolling",
                 fontsize=13)
    fig.tight_layout()
    path = f"{OUT_FIGURES}/5_models_comparison_var_{ASSET}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Salvato: {path}")


def plot_var_differences(forecasts: dict):
    """
    Differenze tra i VaR dei modelli nel tempo (99%).
    Riferimento: EGARCH-SkewT (modello selezionato).
    """
    if "EGARCH-SkewT" not in forecasts:
        print("  ⚠️  EGARCH-SkewT non disponibile per il grafico differenze.")
        return

    ref    = forecasts["EGARCH-SkewT"]["VaR_99"]
    others = {k: v for k, v in forecasts.items() if k != "EGARCH-SkewT"}
    if not others:
        return

    fig, axes = plt.subplots(len(others), 1,
                             figsize=(14, 4 * len(others)), sharex=True)
    if len(others) == 1:
        axes = [axes]

    for ax, (name, df) in zip(axes, others.items()):
        if "VaR_99" not in df.columns:
            continue
        diff = df["VaR_99"].reindex(ref.index) - ref
        ax.plot(diff.index, diff.values,
                color=MODEL_COLORS[name], linewidth=0.8, alpha=0.9)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.fill_between(diff.index, diff.values, 0,
                        where=(diff > 0), alpha=0.2,
                        color=MODEL_COLORS[name],
                        label=f"{name} > EGARCH (sottostima rischio)")
        ax.fill_between(diff.index, diff.values, 0,
                        where=(diff < 0), alpha=0.2, color="gray",
                        label=f"{name} < EGARCH (sovrastima rischio)")
        ax.set_title(f"Δ VaR 99%: {name} − EGARCH-SkewT", fontweight="bold")
        ax.set_ylabel("Differenza VaR")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Data")
    fig.suptitle("Divergenza tra modelli nel tempo (riferimento: EGARCH-SkewT)",
                 fontsize=12)
    fig.tight_layout()
    path = f"{OUT_FIGURES}/5_models_var_differences_{ASSET}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Salvato: {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Sommario
# ═══════════════════════════════════════════════════════════════════════════════
def print_summary(kupiec_df: pd.DataFrame):
    print("\n" + "═" * 60)
    print("  SOMMARIO CONFRONTO MODELLI (distribuzione: SkewT)")
    print("═" * 60)

    for alpha in ALPHAS:
        level = int((1 - alpha) * 100)
        sub   = kupiec_df[kupiec_df["alpha"] == alpha].copy()
        sub["reject"] = sub["kupiec_pvalue"] < 0.05

        print(f"\n  Livello VaR {level}%")
        for _, r in sub.iterrows():
            status = "❌ H0 rifiutata (sottostima rischio)" \
                     if r["reject"] else "✅ H0 non rifiutata (ben calibrato)"
            print(f"    {r['model']:<22} | "
                  f"viol={r['violation_rate']:.4%} | "
                  f"p={r['kupiec_pvalue']:.4f} | {status}")

        calibrated = sub[~sub["reject"]]
        if not calibrated.empty:
            best = calibrated.loc[calibrated["kupiec_pvalue"].idxmax(), "model"]
            print(f"\n    → Modello selezionato al {level}%: {best}")
        else:
            best = sub.loc[sub["kupiec_pvalue"].idxmax(), "model"]
            print(f"\n    → Nessun modello passa Kupiec al {level}%.")
            print(f"       Modello meno peggio: {best}")

    print("\n" + "═" * 60)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    _setup_dirs()

    print("[1] Caricamento risultati Kupiec...")
    kupiec_df = _load_kupiec(MODELS)

    print("[2] Caricamento serie forecast...")
    forecasts = _load_forecasts(MODELS)

    # ── Tabelle ───────────────────────────────────────────────────────────────
    print("\n[3] Tabelle di confronto...")

    pivot = build_kupiec_pivot(kupiec_df)
    print("\n── Kupiec pivot ──")
    print(pivot.to_string())
    pivot.to_csv(f"{OUT_TABLES}/5_kupiec_pivot_{ASSET}.csv")
    print(f"  Salvato: {OUT_TABLES}/5_kupiec_pivot_{ASSET}.csv")

    if forecasts:
        var_stats = build_var_stats(forecasts)
        print("\n── Statistiche descrittive VaR rolling ──")
        print(var_stats.to_string())
        var_stats.to_csv(f"{OUT_TABLES}/5_var_stats_{ASSET}.csv")
        print(f"  Salvato: {OUT_TABLES}/5_var_stats_{ASSET}.csv")

    viol_table = build_violation_table(kupiec_df)
    print("\n── Violation rate vs atteso ──")
    print(viol_table.to_string(index=False))
    viol_table.to_csv(f"{OUT_TABLES}/5_violation_table_{ASSET}.csv", index=False)
    print(f"  Salvato: {OUT_TABLES}/5_violation_table_{ASSET}.csv")

    kupiec_df.to_csv(
        f"{OUT_TABLES}/5_models_comparison_kupiec_{ASSET}.csv", index=False)

    # ── Grafici ───────────────────────────────────────────────────────────────
    if forecasts:
        print("\n[4] Grafici...")
        plot_var_comparison(forecasts)
        plot_var_differences(forecasts)

    # ── Sommario ──────────────────────────────────────────────────────────────
    print_summary(kupiec_df)


if __name__ == "__main__":
    main()