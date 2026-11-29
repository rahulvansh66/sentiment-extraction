# sentiment-extraction

Extract the span of a tweet that carries its sentiment ([task](docs/task.md)).

- **Model**: RoBERTa-base with a QA head (`AutoModelForQuestionAnswering`). Question = sentiment,
  context = tweet. It predicts start and end tokens, and the answer is sliced from the raw tweet.
- **Training**: 3-fold cross-validation; predictions are a 3-fold ensemble.
- **Compute**: Training runs on SageMaker, on-demand `ml.g6.xlarge`
- **Tracking**: DVC (DagsHub) versions the data and pipeline. MLflow (DagsHub) tracks every run. Every run's
  logs go to CloudWatch.

  

## Layout

```
sentiment-extraction/
├── config/
│   └── config.yaml              # all pipeline parameters (DVC params); infra IDs come from SSM, not here
├── data/                        # DVC-tracked, pulled from DagsHub
│   ├── raw/                     # train.csv, inference.csv (Kaggle Tweet Sentiment Extraction)
│   ├── processed/               # folds, holdout test.csv, inference.csv, meta.json (preprocess output)
│   └── raw.dvc
├── docs/
│   └── task.md                  # problem statement and expected output format
├── entrypoints/                 # thin scripts that run inside the SageMaker containers
│   ├── sm_preprocess.py
│   ├── sm_train.py
│   └── sm_predict.py
├── experiments/                 # notebooks (EDA, preprocessing prototype); src/ is the source of truth
├── infra/terraform/
│   ├── bootstrap/               # Terraform state bucket
│   ├── modules/ml_platform/     # bucket, IAM role, secret, SSM params, log group
│   └── envs/dev/
├── reports/                     # git-tracked record of the latest run of each stage
│   ├── preprocess/              # run.json
│   ├── train/                   # run.json, metrics.json
│   ├── predict/                 # submission.csv, summary.json, run.json
│   └── smoke/                   # latest --smoke run
├── requirements/
│   └── sagemaker.txt            # pinned extra packages for the containers
├── scripts/
│   └── put_mlflow_secret.py     # copy MLflow creds from .env into Secrets Manager
├── src/sentiment_extraction/
│   ├── config.py                # config loading, SSM infra lookup
│   ├── data/                    # span_codec.py (tokenize/encode/decode), preprocess.py (raw -> folds)
│   ├── training/                # trainer.py: masked-loss fine-tuning, best-epoch selection, spot resume
│   ├── evaluation/              # metrics.py (word-level Jaccard), submission.py (submission CSV)
│   ├── inference/               # predict.py: fold-ensemble inference from model.tar.gz
│   ├── tracking/                # lineage (git, DVC hashes), MLflow helpers, CloudWatch log shipping
│   └── pipelines/               # DVC stage commands: run (local or SageMaker) and track each step
├── tests/                       # data, decoding, metrics, trainer, lineage and job-spec tests
├── dvc.yaml                     # pipeline: preprocess -> train -> predict
├── dvc.lock
├── pyproject.toml
└── uv.lock
```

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
dvc repro train             # ml.g6.xlarge (on-demand; sagemaker.use_spot for spot), fold/hparams from config/config.yaml
uv run python -m sentiment_extraction.pipelines.train --smoke          # 1 epoch / 2k rows sanity run
uv run python -m sentiment_extraction.pipelines.train --attach <job>   # finish tracking if the launcher died
dvc repro -s predict        # chosen model -> reports/predict/submission.csv (CPU Processing job)
```

### Where each step runs

| Step | Default | Why | Cost |
| --- | --- | --- | --- |
| Preprocess | **Local** | ~31k tweets, tokenizer only (no model, no GPU); about 1 min | $0 |
| Preprocess (option) | SageMaker Processing `ml.t3.medium` | Same code in the AWS CPU container, for data that outgrows a laptop | ~$0.01 per run, plus ~5 min startup |
| Train | SageMaker on-demand `ml.g6.xlarge` (L4, bf16) | Needs a GPU. On-demand because g6/g5 spot often has no capacity in us-east-1; set `sagemaker.use_spot: true` to try spot (cheaper, may wait). T4 `ml.g4dn.xlarge` ($0.736/h) is slower | $1.127/h on-demand |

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

## Metrics (MLflow, SageMaker, `reports/train/metrics.json`)

Three labelled splits are scored with the same decoding (joint start/end search + neutral → full tweet):

| Split | Rows | When | Used for |
| --- | --- | --- | --- |
| `val_*` | the held-out fold | every eval | choosing the checkpoint, AMT (`best_val_jaccard`) |
| `train_*` | fixed `train.train_eval_samples` (5,000) sample of the training folds | every eval | overfitting gap |
| `test_*` | `data/processed/test.csv` holdout (10%) | once per fold, with the chosen checkpoint | the honest final number |

Each split reports `*_jaccard` (the competition metric), `*_jaccard_{pos,neg,neu}`, `*_jaccard_posneg`, `*_exact`
and `*_loss`. The training-sample loss is `train_eval_loss`, because `train_loss` is the running optimisation loss.
`*_jaccard_posneg` is the number to watch: neutral is answered by a rule and scores ~0.97 whatever the model does.

| Group | Names |
| --- | --- |
| Per eval (MLflow key `fold<k>.<name>`, step = optimizer step) | the split metrics above, `train_loss`, `lr`, `grad_norm`, `samples_per_s`, `gpu_mem_gb`, `loss_scale` (fp16) |
| Per epoch | `epoch_time_s` |
| Run summary (top-level MLflow keys) | `best_val_*`, `best_train_jaccard`, `overfit_gap_jaccard`, `test_*`, `best_epoch`, and `test_ensemble_*` (fold-averaged logits) when training several folds |
| Job (added by the launcher) | `job_training_seconds`, `job_billable_seconds`, `job_spot_savings_pct`, `job_spot_interruptions` |

Each run also logs its input data as an MLflow dataset whose digest is the DVC md5. The artifacts are
`oof_fold<k>.csv`, `test_preds_fold<k>.csv` and logits `.npz` files, for error analysis and ensembling.

### Predictions for the inference set (`predict` stage, `submission.csv`)

Training never touches the unlabelled `data/processed/inference.csv`. A separate `predict` stage runs the model you
chose on it, so experiments don't pay for inference, the submission always comes from a chosen model, and
predictions can be regenerated without retraining.

```bash
dvc repro -s predict      # model of the latest training (reports/train/run.json)
uv run python -m sentiment_extraction.pipelines.predict --model-run-id <mlflow run id>   # any earlier run
```

- **Model:** the 3-fold ensemble from `model.tar.gz`. Each fold scores every row, and the logits are averaged, which
  is the same ensemble that training reports as `test_ensemble_*`. Encoding (`max_len`, tokenizer flags) and decoding
  (`top_k`, neutral rule) are read from the archive, so they match how the model was trained.
- **Where:** a CPU SageMaker Processing job (`predict.instance_type`, default `ml.m5.xlarge`). It needs no GPU quota,
  so it never blocks a training job. Each batch is padded only to its longest tweet.
- **Safety checks:** the launcher refuses to run if the model object in S3 is no longer the one training recorded
  (ETag and version ID). The job also re-scores the labelled holdout with the same model. `verify_test_ensemble_jaccard`
  must be within `predict.verify_tolerance` of training's `test_ensemble_jaccard`, or the submission is not written.
- **Outputs:** `reports/predict/submission.csv`, `summary.json` (the verification and timing) and `run.json`
  (which model, data and code). An MLflow run is linked to the training run (`model_run_id`). The averaged logits
  (`inference_logits.npz`) stay in S3.

```
id,selected_text
f87dea47db,"Last session of the day  http://twitpic.com/67ezh"
```

Every per-tweet file the pipeline writes names the tweet column `id`: the submission, the oof/test predictions,
and the logits `.npz` files. `data/processed/*.csv` keeps Kaggle's `textID`, so changing the output naming does not
create a new data version.

## Lineage and reproducibility

| Layer | What is recorded | Where |
| --- | --- | --- |
| **Data** | Raw source (Kaggle competition URL, licence, retrieval date, per-file md5) | `data/raw.dvc` (`desc`/`meta`) |
| | Raw and processed **DVC md5**. Each launcher checks that the files on disk match the lock before running, so a job is never recorded against the wrong dataset version | `dvc.lock`, MLflow tags and Datasets panel |
| | Each preprocessing step (clean, char spans, holdout, folds, tokenizer checks) and its stats | `src/…/data/preprocess.py`, `data/processed/meta.json` |
| | The hash of the data each preprocess run **produced** (`output_md5`, per-file md5s). A training run is linked to the preprocess run that made its data (`upstream_preprocess_run_id`) | `reports/preprocess/run.json`, MLflow |
| **Code** | Git commit, branch and remote. Runs refuse uncommitted or unpushed `src/`, `config/`, `entrypoints/`, `requirements/`, `dvc.yaml`, `pyproject.toml`, `uv.lock` | MLflow tags, SageMaker tag `GitSha`, `run.json` |
| | The exact code shipped to the job: deterministic `sourcedir.tar.gz` (same commit → same bytes on any OS), uploaded once per commit and never overwritten, with its `code_sha256` | `s3://…/code/<sha>/`, MLflow tag `code_sha256` |
| | Resolved config and its hash | `s3://…/runs/<job>/config.resolved.yaml`, MLflow artifact |
| **Model** | `lineage.json` **inside `model.tar.gz`**: commit, code sha256, processed and raw md5, upstream preprocess run, hyperparameters, image and digest, GPU/CUDA/torch runtime, metrics | model artifact, `output.tar.gz`, MLflow `outputs/` |
| | Full `pip freeze` (`requirements.lock.txt`), including transitive dependencies, next to the weights | model artifact, MLflow |
| | The exact model object: S3 `VersionId` and ETag (the bucket is versioned) | MLflow tags, `reports/train/run.json` |
| | MLflow Model Registry version `sentiment-extraction-roberta-qa/<n>`, sourced from the S3 model and linked to its run | DagsHub MLflow registry |

SageMaker jobs read MLflow credentials from Secrets Manager at runtime; none are stored in the job definition or
in any lineage record (tested).

To rerun a result: `git checkout <sha> && dvc pull && dvc repro`. To audit a model you were handed, open the
`lineage.json` inside its `model.tar.gz`.
