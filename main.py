import subprocess
import sys

def run_script(script_name):
    print(f"\n{'='*60}")
    print(f"🔄 Esecuzione in corso: {script_name}...")
    print(f"{'='*60}")
    
    try:
        # Esegue lo script e attende che finisca
        subprocess.run([sys.executable, script_name], check=True)
        print(f"\n✅ {script_name} completato con successo!")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ [ERRORE] L'esecuzione di {script_name} è fallita.")
        print("Interruzione immediata della pipeline per evitare errori a cascata.")
        sys.exit(1)

def main():
    # Definisci qui l'ordine esatto degli step
    # Verranno eseguiti rigorosamente in sequenza (dal primo all'ultimo)
    steps = [
        "step1_pricereturns.py",
        "step2stylizedfacts_test.py",
        "step3a_vol_models_spy.py",
        "step3b_VaR.py",
        
        # Gli step 4a, 4b e 4c vengono eseguiti e ciascuno printerà
        # il completamento prima di procedere al successivo
        "step4a_GARCH-skewt_VaR_backtest.py",
        "step4b_GJRGARCH-skewt_VaR_backtest.py",
        "step4c_EGARCH-skewt_VaR_backtest.py",
        "step5_comparemodels_VaR.py",
        
        "step6_forecast_VaR.py"
    ]

    print("🚀 Inizio esecuzione della pipeline completa...\n")

    for script in steps:
        run_script(script)
        
    print("\n🎉 Tutti gli step della pipeline sono stati completati con successo!")

if __name__ == "__main__":
    main()
