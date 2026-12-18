variable "region" {
  description = "AWS region for the endpoint and bucket; Bedrock is called in the same region."
  type        = string
  default     = "eu-west-3" # Paris: Bedrock bedrock-mantle (Global, EU) and SageMaker serverless
}

variable "aws_profile" {
  description = "AWS CLI profile this module acts with (aws configure sso / aws configure)."
  type        = string
}

variable "model_archive" {
  description = "Path to model.tar.gz from `supplygraph sagemaker-package`."
  type        = string
  default     = "../../data/models/er_review_model.tar.gz"
}

variable "endpoint_name" {
  description = "SageMaker endpoint name; the app reads it from SUPPLYGRAPH_SAGEMAKER_ENDPOINT."
  type        = string
  default     = "supplygraph-er-review"
}

variable "sklearn_image_tag" {
  description = "AWS-managed scikit-learn inference image tag. Its Python (3.9 for 1.2-1) bounds the syntax of deploy/sagemaker/inference.py and er/learned.py."
  type        = string
  default     = "1.2-1-cpu-py3"
}

variable "serverless_memory_mb" {
  description = "Serverless endpoint memory (1024-6144, steps of 1024)."
  type        = number
  default     = 2048
  validation {
    condition     = contains([1024, 2048, 3072, 4096, 5120, 6144], var.serverless_memory_mb)
    error_message = "serverless_memory_mb must be one of 1024, 2048, ..., 6144."
  }
}

variable "serverless_max_concurrency" {
  description = "Concurrent invocations; resolve sends one batch at a time, so 2 is plenty."
  type        = number
  default     = 2
}

variable "app_user_name" {
  description = "Existing IAM user to attach the app policy to (empty: attach it yourself, e.g. to a role)."
  type        = string
  default     = ""
}
