# How much data before explanations settle?

**Question:** Does the feature ranking stop changing as training data grows?

## Result

![result](figure.png)

| rows_used | agreement_with_full | spread |
|---|---|---|
| 50 | 0.7934 | 0.0476 |
| 100 | 0.8983 | 0.0123 |
| 200 | 0.8892 | 0.0216 |
| 300 | 0.9269 | 0.0067 |
| 450 | 0.9479 | 0.01 |

Agreement with the full-data ranking rises from 0.79 at 50 rows to 0.95 at 450.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

Smaller samples are nested in larger ones, which flatters the agreement.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
