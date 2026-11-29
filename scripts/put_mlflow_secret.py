"""Copy the DagsHub MLflow credentials from .env into the Terraform-created Secrets Manager secret.

Kept outside Terraform so the token never lands in Terraform state. Re-run after rotating the token.
    uv run python scripts/put_mlflow_secret.py
"""
import json

import boto3

from sentiment_extraction.config import load_config, load_infra
from sentiment_extraction.tracking.mlflow_utils import MLFLOW_KEYS, load_local_credentials


def main():
    cfg = load_config()
    infra = load_infra(cfg)
    creds = load_local_credentials()
    sm = boto3.client("secretsmanager", region_name=cfg.project.region)
    sm.put_secret_value(SecretId=infra.secret_arn, SecretString=json.dumps({k: creds[k] for k in MLFLOW_KEYS}))
    print(f"updated {infra.secret_arn} with keys {list(MLFLOW_KEYS)}")


if __name__ == "__main__":
    main()
