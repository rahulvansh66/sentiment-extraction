output "bucket" {
  value = aws_s3_bucket.ml.bucket
}

output "role_arn" {
  value = aws_iam_role.sagemaker.arn
}

output "secret_arn" {
  value = aws_secretsmanager_secret.mlflow.arn
}

output "secret_name" {
  value = aws_secretsmanager_secret.mlflow.name
}

output "pipelines_log_group" {
  value = aws_cloudwatch_log_group.pipelines.name
}
