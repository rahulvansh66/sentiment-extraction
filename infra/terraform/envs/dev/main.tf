terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 6.0" }
  }

  # Created by infra/terraform/bootstrap. S3-native locking (no DynamoDB table).
  backend "s3" {
    bucket       = "sentiment-extraction-dev-tfstate-184089714381"
    key          = "dev/ml-platform/terraform.tfstate"
    region       = "us-east-1"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { Project = var.project, Environment = var.env, ManagedBy = "terraform" }
  }
}

module "ml_platform" {
  source              = "../../modules/ml_platform"
  project             = var.project
  env                 = var.env
  ssm_prefix          = "/${var.project}/${var.env}"
  pipelines_log_group = "/${var.project}/${var.env}/pipelines"
  budget_alert_email  = var.budget_alert_email
  monthly_budget_usd  = var.monthly_budget_usd
}

variable "project" {
  type    = string
  default = "sentiment-extraction"
}

variable "env" {
  type    = string
  default = "dev"
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "budget_alert_email" {
  type    = string
  default = null
}

variable "monthly_budget_usd" {
  type    = number
  default = 20
}

output "bucket" {
  value = module.ml_platform.bucket
}

output "role_arn" {
  value = module.ml_platform.role_arn
}

output "secret_name" {
  value = module.ml_platform.secret_name
}

output "pipelines_log_group" {
  value = module.ml_platform.pipelines_log_group
}
