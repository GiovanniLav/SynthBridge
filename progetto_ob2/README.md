# Progetto OB2 — Analisi Statistica e Bilanciamento con TabDiff

Pipeline di analisi per **OB2** del corso di *Statistica e Analisi dei Dati* sui 5 dataset UCI sbilanciati (`Adult`, `Default`, `Shoppers`, `MAGIC`, `Bank Marketing`).

## Ordine di esecuzione

```bash
conda activate tabdiff_gpu   # oppure qualsiasi ambiente Python con torch, pandas, scikit-learn, scipy, matplotlib, seaborn, tqdm, xlrd
cd progetto_ob2

python 01_download_e_eda.py
python 02_bilanciamento_tabdiff.py
python 03_analisi_fedelta_duplicati.py
python 04_classificazione_rq4.py
```

## Struttura
* `01_download_e_eda.py` — download automatico dei 5 dataset UCI, grafici EDA (sbilanciamento, istogrammi, boxplot, correlazioni, scatter plot) e pulizia (`NA`, duplicati, outlier IQR).
* `02_bilanciamento_tabdiff.py` — split stratificato 80/20, addestramento di TabDiff (GPU/CPU), generazione `synth_full`, bilanciamento 50/50 della classe minoritaria e ablation RQ3 (*Learnable vs Fixed*, *Pulito vs Grezzo*).
* `03_analisi_fedelta_duplicati.py` — metriche del paper (**Shape** KST/TVD, **Trend** Pearson/Contingency, **C2ST**), diversità, duplicati e privacy **DCR**.
* `04_classificazione_rq4.py` — confronto sul Test reale tra *Originale sbilanciato*, *Random Oversampling* e *TabDiff bilanciato* con Logistic Regression, Random Forest e HistGradientBoosting.
* `results/` e `figures/` — tabelle CSV e grafici PNG generati per la relazione.
