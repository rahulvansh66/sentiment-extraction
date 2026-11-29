# sentiment-extraction

Extract the span of a tweet that carries its sentiment ([task](docs/task.md)). The model is RoBERTa-base with a
QA head (`AutoModelForQuestionAnswering`): question = sentiment, context = tweet. It predicts start and end tokens,
and the answer is sliced from the raw tweet. Preprocessing runs locally by default. Training runs on SageMaker
spot GPUs. DVC (DagsHub) versions the data and pipeline, MLflow (DagsHub) tracks every run, and every run's logs
go to CloudWatch.

## Layout

| Path | What |
| --- | --- |
| `config/config.yaml` | All pipeline parameters (DVC params). Infra IDs come from SSM, not from here |
| `src/sentiment_extraction/data/` | `span_codec.py` (tokenize/encode/decode), `preprocess.py` (raw → folds) |
| `src/sentiment_extraction/training/` | `trainer.py`: masked-loss fine-tuning, best-epoch selection, spot resume |
| `src/sentiment_extraction/evaluation/` | Word-level Jaccard |
| `src/sentiment_extraction/tracking/` | Lineage (git, DVC hashes), MLflow helpers, CloudWatch log shipping |
| `src/sentiment_extraction/pipelines/` | DVC stage commands: run (local or SageMaker) and track each step |
| `entrypoints/` | Thin scripts that run inside the SageMaker containers |
| `requirements/sagemaker.txt` | Pinned extra packages for the containers |
| `infra/terraform/` | `bootstrap/` (state bucket), `modules/ml_platform/` (bucket, role, secret, SSM, log group), `envs/dev/` |
| `experiments/` | Notebooks (EDA, preprocessing prototype). `src/` is the source of truth |
| `tests/` | Notebook-parity, config and SageMaker job-spec tests |
| `reports/` | Git-tracked record of the latest run of each stage (`run.json`) and training metrics |

## Setup

```bash
uv sync                                       # project + dev deps
dvc pull                                      # data from DagsHub
cd infra/terraform/bootstrap && terraform init && terraform apply    # once: state bucket
cd ../envs/dev && terraform init && terraform apply                  # bucket, role, secret, SSM params, log group
uv run python scripts/put_mlflow_secret.py    # copy MLflow creds from .env into Secrets Manager
uv run pytest
```

## Run

The pipeline refuses to run on uncommitted or unpushed code, so commit and push first.

```bash
dvc repro preprocess        # local by default -> data/processed (+ reports/preprocess/run.json)
dvc push && git add dvc.lock reports && git commit -m "..." && git push
dvc repro train             # spot ml.g4dn.xlarge, fold/hparams from config/config.yaml
uv run python -m sentiment_extraction.pipelines.train --smoke          # 1 epoch / 2k rows sanity run
uv run python -m sentiment_extraction.pipelines.train --attach <job>   # finish tracking if the launcher died
```

### Where each step runs

| Step | Default | Why | Cost |
| --- | --- | --- | --- |
| Preprocess | **Local** | ~31k tweets, tokenizer only (no model, no GPU); about 1 min | $0 |
| Preprocess (option) | SageMaker Processing `ml.t3.medium` | Same code in the AWS CPU container, for data that outgrows a laptop | ~$0.01 per run, plus ~5 min startup |
| Train | SageMaker spot `ml.g4dn.xlarge` (T4, fp16) | Needs a GPU | ~$0.10–0.15 per fold on spot |

To run preprocessing in AWS, set `preprocess.runner: sagemaker` in `config/config.yaml`, or pass it once:
`python -m sentiment_extraction.pipelines.preprocess --runner sagemaker`. Either runner produces byte-identical
outputs. The runner and instance settings are excluded from the stage's DVC params, so switching runner never
re-triggers preprocessing or retraining.

**Avoiding wasted compute:**
- `dvc repro` reruns a stage only when its code, inputs or output-affecting params change.
- `data/processed/meta.json` contains only settings and data stats, no timestamps or run IDs. Rerunning
  preprocessing on unchanged inputs therefore gives the same DVC hash, and training is not invalidated.

### Logs

| Run | CloudWatch log group | Stream |
| --- | --- | --- |
| Local pipeline step | `/sentiment-extraction/dev/pipelines` (30-day retention, Terraform-managed) | run name, e.g. `se-preprocess-local-<sha>-<time>` |
| SageMaker Processing | `/aws/sagemaker/ProcessingJobs` | `<job name>/…` |
| SageMaker Training | `/aws/sagemaker/TrainingJobs` | `<job name>/…` |

Local runs still print to the console; the same output is also streamed to CloudWatch. The log location is recorded
in `reports/<stage>/run.json` and on the MLflow run.

## Reproducibility

Each run records:
- the **git commit** (the pipeline refuses uncommitted or unpushed code)
- the **DVC md5** of its data (data is uploaded to `s3://…/data/<stage>/<md5>/`, which never changes)
- the **resolved config** (`s3://…/runs/<job>/config.resolved.yaml`)
- the **image digest** and the pinned package versions

These are written to the MLflow run on DagsHub, to `reports/<stage>/run.json`, and to SageMaker job tags (`GitSha`,
`MlflowRunId`). SageMaker jobs read MLflow credentials from Secrets Manager at runtime; none are stored in the job
definition.

To rerun a result: `git checkout <sha> && dvc pull && dvc repro`.
