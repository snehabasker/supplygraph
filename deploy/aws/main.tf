# SupplyGraph on AWS: the ER review gate as a SageMaker serverless endpoint, and the IAM
# policy the app needs to call it and Claude on Amazon Bedrock. See docs/aws.md, docs/adr/0023.
#
# Cost shape: serverless inference bills per request and per GB-second of compute; with no
# traffic it costs nothing (one cold start, a few seconds, after idle). S3 holds a ~2 KB
# archive. `terraform destroy` removes everything, the bucket included (force_destroy).

data "aws_caller_identity" "this" {}
data "aws_partition" "this" {}

locals {
  account   = data.aws_caller_identity.this.account_id
  partition = data.aws_partition.this.partition
  archive   = abspath(var.model_archive)
  # A new model archive -> a new S3 key, model and endpoint config; the endpoint switches to
  # them in place (create_before_destroy), so `resolve` never sees a missing model.
  model_hash = substr(filemd5(local.archive), 0, 10)
}

# --- model archive -------------------------------------------------------------------------

resource "aws_s3_bucket" "models" {
  bucket        = "supplygraph-models-${local.account}-${var.region}"
  force_destroy = true # demo account: `terraform destroy` must leave nothing behind
}

resource "aws_s3_bucket_public_access_block" "models" {
  bucket                  = aws_s3_bucket.models.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_ownership_controls" "models" {
  bucket = aws_s3_bucket.models.id
  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "models" {
  bucket = aws_s3_bucket.models.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_object" "model" {
  bucket = aws_s3_bucket.models.id
  key    = "er-review/${local.model_hash}/model.tar.gz"
  source = local.archive
  etag   = filemd5(local.archive)
}

# --- SageMaker execution role (what the endpoint itself may do) ----------------------------

data "aws_iam_policy_document" "sagemaker_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "sagemaker" {
  name               = "supplygraph-sagemaker-${var.region}"
  assume_role_policy = data.aws_iam_policy_document.sagemaker_assume.json
}

data "aws_iam_policy_document" "sagemaker" {
  statement {
    sid       = "ReadModelArchive"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.models.arn}/er-review/*"]
  }
  statement {
    sid = "PullManagedImage"
    # The scikit-learn image lives in an AWS-owned ECR registry; the token call has no resource.
    actions = ["ecr:GetAuthorizationToken", "ecr:BatchGetImage",
    "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"]
    resources = ["*"]
  }
  statement {
    sid     = "Logs"
    actions = ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"]
    resources = [
      "arn:${local.partition}:logs:${var.region}:${local.account}:log-group:/aws/sagemaker/*",
    ]
  }
  statement {
    sid       = "Metrics"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]
    condition {
      test     = "StringLike"
      variable = "cloudwatch:namespace"
      values   = ["/aws/sagemaker/*", "AWS/SageMaker"]
    }
  }
}

resource "aws_iam_role_policy" "sagemaker" {
  role   = aws_iam_role.sagemaker.id
  policy = data.aws_iam_policy_document.sagemaker.json
}

# --- model, endpoint config, endpoint ------------------------------------------------------

data "aws_sagemaker_prebuilt_ecr_image" "sklearn" {
  repository_name = "sagemaker-scikit-learn"
  image_tag       = var.sklearn_image_tag
}

resource "aws_sagemaker_model" "review" {
  name               = "${var.endpoint_name}-${local.model_hash}"
  execution_role_arn = aws_iam_role.sagemaker.arn

  primary_container {
    image          = data.aws_sagemaker_prebuilt_ecr_image.sklearn.registry_path
    model_data_url = "s3://${aws_s3_bucket.models.id}/${aws_s3_object.model.key}"
    environment = {
      # The archive's code/ dir: inference.py + learned.py (supplygraph sagemaker-package).
      SAGEMAKER_PROGRAM          = "inference.py"
      SAGEMAKER_SUBMIT_DIRECTORY = "/opt/ml/model/code"
      SAGEMAKER_REGION           = var.region
    }
  }

  # The role's policy must exist before SageMaker validates access to the archive.
  depends_on = [aws_iam_role_policy.sagemaker]

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_sagemaker_endpoint_configuration" "review" {
  name = "${var.endpoint_name}-${local.model_hash}"

  production_variants {
    variant_name = "AllTraffic"
    model_name   = aws_sagemaker_model.review.name
    serverless_config {
      memory_size_in_mb = var.serverless_memory_mb
      max_concurrency   = var.serverless_max_concurrency
    }
  }

  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_sagemaker_endpoint" "review" {
  name                 = var.endpoint_name
  endpoint_config_name = aws_sagemaker_endpoint_configuration.review.name
}

# --- what the app (resolve, the API, the worker) may do ------------------------------------

data "aws_iam_policy_document" "app" {
  statement {
    sid       = "ScoreReviewBand"
    actions   = ["sagemaker:InvokeEndpoint"]
    resources = [aws_sagemaker_endpoint.review.arn]
  }
  statement {
    sid = "ClaudeOnBedrock"
    # Claude through the Messages API on bedrock-mantle (SigV4). One action, but not yet
    # scoped to model ARNs: narrow `resources` once the live AccessDenied shows their format
    # (docs/aws.md, "Open items"). Bedrock model access is granted separately in the console.
    actions   = ["bedrock-mantle:CreateInference"]
    resources = ["*"]
  }
}

resource "aws_iam_policy" "app" {
  name        = "supplygraph-app-${var.region}"
  description = "SupplyGraph: invoke the ER review-gate endpoint and Claude on Bedrock."
  policy      = data.aws_iam_policy_document.app.json
}

resource "aws_iam_user_policy_attachment" "app" {
  count      = var.app_user_name == "" ? 0 : 1
  user       = var.app_user_name
  policy_arn = aws_iam_policy.app.arn
}
