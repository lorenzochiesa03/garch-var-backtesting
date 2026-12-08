import subprocess
import sys

def run_script(script_name):
    print(f"\n{'='*60}")
    print(f"🔄 Esecuzione in corso: {script_name}...")
    print(f"{'='*60}")
    
    try:
        # Inietta un wrapper ad-hoc per mostrare le figure a schermo oltre che salvarle
        wrapper_code = f"""
import sys
import runpy

try:
    import matplotlib.pyplot as plt
    import matplotlib.figure
    
    _orig_savefig = plt.savefig
    def _new_savefig(*args, **kwargs):
        _orig_savefig(*args, **kwargs)
        plt.show(block=True)
    plt.savefig = _new_savefig
    
    _orig_fig_savefig = matplotlib.figure.Figure.savefig
    def _new_fig_savefig(self, *args, **kwargs):
        _orig_fig_savefig(self, *args, **kwargs)
        plt.show(block=True)
    matplotlib.figure.Figure.savefig = _new_fig_savefig
except ImportError:
    pass

sys.argv = ['{script_name}']
runpy.run_path('{script_name}', run_name='__main__')
"""
        subprocess.run([sys.executable, "-c", wrapper_code], check=True)
        print(f"\n✅ {script_name} completato con successo!")
    except subprocess.CalledProcessError as e:
        print(f"\n [ERRORE] L'esecuzione di {script_name} è fallita.")
        print("Interruzione immediata della pipeline per evitare errori a cascata.")
        sys.exit(1)

def main():
    # Definisce qui l'ordine esatto degli step
    # Verranno eseguiti in sequenza (dal primo all'ultimo)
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

    print("🚀 Inizio esecuzione della pipeline completa interattiva...\n")

    for i, script in enumerate(steps):
        run_script(script)
        
        # Chiedi conferma per lo step successivo, a meno che non sia l'ultimo step
        if i < len(steps) - 1:
            while True:
                next_script = steps[i+1]
                risposta = input(f"\n Avviare lo step successivo ({next_script})? [s/n/invio per procedere]: ").strip().lower()
                if risposta in ['', 's', 'si', 'y', 'yes']:
                    break
                elif risposta in ['n', 'no']:
                    print("\n Esecuzione interrotta dall'utente. Arrivederci!")
                    sys.exit(0)
                else:
                    print("Risposta non valida. Inserisci 's' o premi Invio per continuare, 'n' per interrompere.")

    print("\n Tutti gli step della pipeline sono stati completati con successo!")

if __name__ == "__main__":
    main()
