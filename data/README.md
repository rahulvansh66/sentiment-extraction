# Data

The CSVs are versioned with DVC and stored on DagsHub. Run `dvc pull` to download them.
`data/raw` is tracked by `raw.dvc`; `data/processed` is an output of the `preprocess` stage in `dvc.yaml`
(regenerate with `dvc repro preprocess`, which runs locally by default; see the root README).

## Naming convention

| File | What it is | Labels (`selected_text`) |
| --- | --- | --- |
| `raw/train.csv` | Kaggle training set | yes |
| `raw/inference.csv` | Kaggle "test" set. Used only to generate predictions | **no** |
| `processed/train_folds.csv` | Cleaned train set, with char spans and a `kfold` column for CV | yes |
| `processed/inference.csv` | Cleaned inference set | **no** |
| `processed/test.csv` | *(planned)* Labeled holdout split from `train.csv`, never used for training or CV | yes |
| `processed/meta.json` | Preprocessing settings training must reuse (`max_len`, tokenizer flags) and data stats. No run-specific fields, so the DVC hash depends only on the data. Run lineage is in `reports/preprocess/run.json` | — |

- **train / validation:** rows of `train_folds.csv`. Fold `k` validates and the other folds train.
- **test:** the labeled holdout only. Score on it once, at the end.
- **inference:** the unlabeled Kaggle set. We can't score it, only predict on it.

In code, the variable names follow the files: `train`, `valid`, `test`, `infer`.
