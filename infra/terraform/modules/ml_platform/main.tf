terraform {
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 6.0" }
  }
}

data "aws_caller_identity" "current" {}
data "aws_region" "current" {}

locals {
  name       = "${var.project}-${var.env}"
  account_id = data.aws_caller_identity.current.account_id
  region     = data.aws_region.current.region
}

# ------------------------------------------------------------------ artifacts bucket
resource "aws_s3_bucket" "ml" {
  bucket        = "${local.name}-${local.account_id}-use1"
  force_destroy = var.force_destroy_bucket
}

resource "aws_s3_bucket_versioning" "ml" {
  bucket = aws_s3_bucket.ml.id
  versioning_configuration { status = "Enabled" }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "ml" {
  bucket = aws_s3_bucket.ml.id
  rule {
    apply_server_side_encryption_by_default { sse_algorithm = "AES256" }
  }
}

resource "aws_s3_bucket_public_access_block" "ml" {
  bucket                  = aws_s3_bucket.ml.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_policy" "ml_tls_only" {
  bucket = aws_s3_bucket.ml.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "DenyInsecureTransport"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:*"
      Resource  = [aws_s3_bucket.ml.arn, "${aws_s3_bucket.ml.arn}/*"]
      Condition = { Bool = { "aws:SecureTransport" = "false" } }
    }]
  })
  depends_on = [aws_s3_bucket_public_access_block.ml]
}

resource "aws_s3_bucket_lifecycle_configuration" "ml" {
  bucket = aws_s3_bucket.ml.id

  rule {
    id     = "expire-spot-checkpoints"
    status = "Enabled"
    filter { prefix = "checkpoints/" }
    expiration { days = var.checkpoint_retention_days }
  }

  rule {
    id     = "noncurrent-and-multipart-cleanup"
    status = "Enabled"
    filter {}
    noncurrent_version_expiration { noncurrent_days = var.noncurrent_retention_days }
    abort_incomplete_multipart_upload { days_after_initiation = 7 }
  }

  depends_on = [aws_s3_bucket_versioning.ml]
}

# ------------------------------------------------------------------ logs for pipeline steps run outside SageMaker
# (SageMaker jobs log to /aws/sagemaker/* automatically.) One stream per run, named after the run.
resource "aws_cloudwatch_log_group" "pipelines" {
  name              = var.pipelines_log_group
  retention_in_days = var.log_retention_days
}

# ------------------------------------------------------------------ MLflow credentials (value set out of band)
resource "aws_secretsmanager_secret" "mlflow" {
  name                    = "${var.project}/${var.env}/dagshub-mlflow"
  description             = "DagsHub MLflow tracking URI/username/token for SageMaker jobs. Value set by scripts/put_mlflow_secret.py."
  recovery_window_in_days = 7
}

# ------------------------------------------------------------------ SageMaker execution role (least privilege)
data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [local.account_id]
    }
  }
}

resource "aws_iam_role" "sagemaker" {
  name                 = "${local.name}-sagemaker-execution"
  assume_role_policy   = data.aws_iam_policy_document.assume.json
  max_session_duration = 3600 * 12
}

data "aws_iam_policy_document" "sagemaker" {
  statement {
    sid       = "BucketList"
    actions   = ["s3:ListBucket", "s3:GetBucketLocation"]
    resources = [aws_s3_bucket.ml.arn]
  }
  statement {
    sid       = "BucketObjects"
    actions   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:AbortMultipartUpload"]
    resources = ["${aws_s3_bucket.ml.arn}/*"]
  }
  statement {
    sid       = "EcrAuth"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }
  statement {
    sid       = "PullAwsDeepLearningContainers"
    actions   = ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"]
    resources = ["arn:aws:ecr:${local.region}:${var.dlc_registry_account}:repository/*"]
  }
  statement {
    sid     = "Logs"
    actions = ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"]
    resources = [
      "arn:aws:logs:${local.region}:${local.account_id}:log-group:/aws/sagemaker/*",
      "arn:aws:logs:${local.region}:${local.account_id}:log-group:/aws/sagemaker/*:log-stream:*",
    ]
  }
  statement {
    sid       = "Metrics"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]
    condition {
      test     = "StringLike"
      variable = "cloudwatch:namespace"
      values   = ["/aws/sagemaker/*", "aws/sagemaker/*"]
    }
  }
  statement {
    sid       = "ReadMlflowSecret"
    actions   = ["secretsmanager:GetSecretValue"]
    resources = [aws_secretsmanager_secret.mlflow.arn]
  }
}

resource "aws_iam_role_policy" "sagemaker" {
  name   = "${local.name}-sagemaker-execution"
  role   = aws_iam_role.sagemaker.id
  policy = data.aws_iam_policy_document.sagemaker.json
}

# ------------------------------------------------------------------ discovery for the pipeline code
resource "aws_ssm_parameter" "bucket" {
  name  = "${var.ssm_prefix}/bucket"
  type  = "String"
  value = aws_s3_bucket.ml.bucket
}

resource "aws_ssm_parameter" "role_arn" {
  name  = "${var.ssm_prefix}/role_arn"
  type  = "String"
  value = aws_iam_role.sagemaker.arn
}

resource "aws_ssm_parameter" "secret_arn" {
  name  = "${var.ssm_prefix}/secret_arn"
  type  = "String"
  value = aws_secretsmanager_secret.mlflow.arn
}

# ------------------------------------------------------------------ optional cost guard
resource "aws_budgets_budget" "monthly" {
  count        = var.budget_alert_email == null ? 0 : 1
  name         = "${local.name}-monthly"
  budget_type  = "COST"
  limit_amount = tostring(var.monthly_budget_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  cost_filter {
    name   = "TagKeyValue"
    values = ["user:Project$${var.project}"]
  }

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.budget_alert_email]
  }
}
