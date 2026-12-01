# TabDiff — Note di integrazione in SynthBridge

## Riferimento e licenza
* **Paper:** Juntong Shi, Minkai Xu, Harper Hua, Hengrui Zhang, Stefano Ermon, Jure Leskovec, *"TabDiff: a Mixed-type Diffusion Model for Tabular Data Generation"*, ICLR 2025 (https://arxiv.org/abs/2410.20626).
* **Codice sorgente originale:** https://github.com/MinkaiXu/TabDiff (licenza **MIT**).

## Scelte implementative
* **Moduli core integrati (`tabdiff_core/`):** poiche' il repository ufficiale di TabDiff e' organizzato come collezione di script di ricerca (con dipendenze pesanti per logging/benchmark come `wandb`, `sdmetrics`, `xgboost`, `transformers`), sono stati estratti i soli 4 moduli core del modello (`noise_schedule.py`, `transformer.py`, `main_modules.py`, `unified_ctime_diffusion.py`) con due piccoli fix di portabilita' (`device=device` sui tensori di loss vuoti e `t.squeeze(-1)` per batch di dimensione 1).
* **Preprocessing e gestione `NA`:**
  * Colonne numeriche: imputazione dei valori mancanti con la media di colonna seguita da `QuantileTransformer(output_distribution="normal")`, in linea con il paper. In decodifica le colonne intere (`info["integer_columns"]`) vengono arrotondate e castate a `Int64`.
  * Colonne categoriche: i valori mancanti vengono mappati a un token dedicato (`<SYNTHBRIDGE_NA>`), codificati con `OrdinalEncoder` e ripristinati a `pd.NA` in fase di decodifica.
  * Supporto completo per dataset misti (`iris`), solo numerici (`mtcars`, `airquality`) e solo categorici.
* **Addestramento e parametri di default:** addestramento con `AdamW`, `ReduceLROnPlateau`, media mobile esponenziale (EMA) dei pesi con warmup iniziale (`min(ema_decay, (1 + step) / (10 + step))`) e peso fisso `1.0` su loss discreta e continua per preservare le correlazioni anche su run brevi. I default (`steps=600`, `dim_t=256`, `batch_size=512`) sono stati calibrati per prove rapide in aula su CPU (~14 s su `iris`); per esperimenti di alta qualita' su dataset piu' grandi si consiglia di aumentare `steps` (1500–4000) e `dim_t` (512–1024).
* **Dipendenze (`requirements.txt`):** versioni fissate compatibili con Python 3.10–3.13, con wheel `torch` CPU di default per evitare download di diversi GB su macchine senza GPU NVIDIA (basta rimuovere `--extra-index-url` per usare CUDA).

## Tempi di esecuzione osservati (CPU, parametri di default)
| Dataset | Dimensione input | Righe generate | Tempo osservato |
|---|---|---|---|
| `iris` (misto) | 150 × 5 | 150 | ~11.3 s |
| `mtcars` (solo numerico) | 32 × 11 | 100 | ~6.7 s |
| `airquality` (con `NA`) | 153 × 6 | 150 | ~7.2 s |

## Limiti noti
* Su dataset molto piccoli (es. `mtcars`, 32 righe) 200 epoche sono sufficienti per un test funzionale, ma per una migliore fedelta' delle distribuzioni discrete/intere e' opportuno aumentare `steps`.
* I valori mancanti nelle colonne numeriche vengono imputati alla media prima dell'addestramento: i dati sintetici numerici generati non contengono quindi `NA`.
* L'imputazione condizionata con Classifier-Free Guidance (`y_only` / `sample_impute`) prevista nel paper non e' esposta in questo adapter, che si concentra sulla generazione incondizionata/data augmentation richiesta da SynthBridge.
