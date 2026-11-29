variable "project" {
  type = string
}

variable "env" {
  type = string
}

variable "ssm_prefix" {
  description = "Must match tracking.ssm_prefix in config/config.yaml"
  type        = string
}

variable "dlc_registry_account" {
  description = "AWS Deep Learning Containers registry account (us-east-1)"
  type        = string
  default     = "763104351884"
}

variable "checkpoint_retention_days" {
  type    = number
  default = 14
}

variable "noncurrent_retention_days" {
  type    = number
  default = 30
}

variable "force_destroy_bucket" {
  description = "Allow terraform destroy to delete a non-empty bucket (keep false outside throwaway envs)"
  type        = bool
  default     = false
}

variable "budget_alert_email" {
  description = "If set, creates a monthly cost budget filtered on the Project tag"
  type        = string
  default     = null
}

variable "monthly_budget_usd" {
  type    = number
  default = 20
}

variable "pipelines_log_group" {
  description = "CloudWatch log group for pipeline steps run locally; must match tracking.cloudwatch_log_group"
  type        = string
}

variable "log_retention_days" {
  type    = number
  default = 30
}
