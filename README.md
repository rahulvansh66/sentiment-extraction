# sentiment-extraction

Extract the span of a tweet that carries its sentiment ([task](docs/task.md)). The model is RoBERTa-base with a
QA head (`AutoModelForQuestionAnswering`): question = sentiment, context = tweet. It predicts start and end tokens,
and the answer is sliced from the raw tweet. Training runs on SageMaker spot GPUs. DVC (DagsHub) versions the data
and pipeline, and MLflow (DagsHub) tracks every run.

## Layout

| Path | What |
| --- | --- |
| `config/config.yaml` | All pipeline parameters (DVC params). Infra IDs come from SSM, not from here |
| `src/sentiment_extraction/data/` | `span_codec.py` (tokenize/encode/decode), `preprocess.py` (raw → folds) |
| `src/sentiment_extraction/training/` | `trainer.py`: masked-loss fine-tuning, best-epoch selection, spot resume |
| `src/sentiment_extraction/evaluation/` | Word-level Jaccard |
| `src/sentiment_extraction/tracking/` | Lineage (git, DVC hashes) and MLflow helpers |
| `src/sentiment_extraction/pipelines/` | DVC stage commands that launch and track SageMaker jobs |
| `entrypoints/` | Thin scripts that run inside the SageMaker containers |
| `requirements/sagemaker.txt` | Pinned extra packages for the containers |
| `infra/terraform/` | `bootstrap/` (state bucket), `modules/ml_platform/`, `envs/dev/` |
| `experiments/` | Notebooks (EDA, preprocessing prototype). `src/` is the source of truth |
| `tests/` | Notebook-parity, config and SageMaker job-spec tests |

## Setup

```bash
uv sync                                       # project + dev deps
dvc pull                                      # data from DagsHub
cd infra/terraform/bootstrap && terraform init && terraform apply    # once: state bucket
cd ../envs/dev && terraform init && terraform apply                  # bucket, role, secret, SSM params
uv run python scripts/put_mlflow_secret.py    # copy MLflow creds from .env into Secrets Manager
uv run pytest
```

## Run

```bash
dvc repro preprocess        # SageMaker Processing (ml.t3.medium) -> data/processed
dvc push && git commit dvc.lock -m "..." && git push
dvc repro train             # spot ml.g4dn.xlarge, fold/hparams from config/config.yaml
uv run python -m sentiment_extraction.pipelines.train --smoke   # 1 epoch / 2k rows sanity run
```

## Reproducibility

Each job records:
- the **git commit** (the launcher refuses uncommitted or unpushed code)
- the **DVC md5** of its data (data is uploaded to `s3://…/data/<stage>/<md5>/`, which never changes)
- the **resolved config** (`s3://…/runs/<job>/config.resolved.yaml`)
- the **image digest** and the pinned package versions

These are written to the MLflow run on DagsHub and to SageMaker job tags (`GitSha`, `MlflowRunId`). The job reads
MLflow credentials from Secrets Manager at runtime; none are stored in the job definition.

To rerun a result: `git checkout <sha> && dvc pull && dvc repro`.
