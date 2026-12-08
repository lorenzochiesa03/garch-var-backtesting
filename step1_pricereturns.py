import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# ── Configurazione ────────────────────────────────────────────────────────────
TICKERS = ["SPY", "XLF", "XLK", "XLE", "XLV"]
START   = "2010-01-01"
END     = "2026-03-28"   # data fissa: riproduce i risultati in outputs/ (per aggiornare: datetime.today().strftime("%Y-%m-%d"))


# ── Funzioni ──────────────────────────────────────────────────────────────────
def download_prices(tickers: list[str], start: str, end: str):
    """
    Scarica i prezzi di chiusura aggiustati da Yahoo Finance.
    Restituisce un DataFrame con colonne = tickers, index = date.
    """
    data = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError("Download fallito: nessun dato ricevuto. "
                         "Controlla i ticker o la connessione.")

    prices = data["Close"].copy() if isinstance(data.columns, pd.MultiIndex) \
             else data[["Close"]].rename(columns={"Close": tickers[0]})        

    # Rimuove righe con tutti NaN, poi segnala colonne con dati mancanti
    prices = prices.dropna(how="all")
    missing = prices.isna().sum()
    if missing.any():
        print("⚠️  Valori mancanti per ticker:\n", missing[missing > 0])
        prices = prices.dropna()   # rimuove righe con qualsiasi NaN

    return prices


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Calcola i log-return giornalieri: r_t = ln(P_t / P_{t-1}).
    """
    returns = np.log(prices / prices.shift(1)).dropna()
    return returns


def print_summary(returns: pd.DataFrame) -> None:
    """
    Stampa statistiche descrittive essenziali per ogni ticker.
    """
    stats = returns.describe().T                          # mean, std, min, max…
    stats["skewness"] = returns.skew()
    stats["kurtosis"] = returns.kurt()                    # excess kurtosis
    print("\n── Statistiche descrittive dei log-return ──")
    print(stats[["mean", "std", "min", "max", "skewness", "kurtosis"]]
          .round(6).to_string())


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print(f"Periodo: {START} → {END}")

    # 1. Download prezzi
    prices = download_prices(TICKERS, START, END)
    print(f"\nPrezzi scaricati  — shape: {prices.shape}")
    print(prices.head())
    prices.to_csv("prices.csv")
    print("Salvato: prices.csv")

    # 2. Log-returns
    returns = compute_log_returns(prices)
    print(f"\nLog-return calcolati — shape: {returns.shape}")
    print(returns.head())
    returns.to_csv("returns.csv")
    print("Salvato: returns.csv")

    # 3. Statistiche descrittive
    print_summary(returns)


if __name__ == "__main__":
    main()