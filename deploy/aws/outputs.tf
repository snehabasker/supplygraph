output "endpoint_name" {
  description = "Set SUPPLYGRAPH_SAGEMAKER_ENDPOINT to this."
  value       = aws_sagemaker_endpoint.review.name
}

output "model_version" {
  description = "First 10 hex digits of the deployed archive's MD5 (model + inference code)."
  value       = local.model_hash
}

output "app_policy_arn" {
  description = "Attach to the identity the app runs as (IAM user, SSO permission set, IRSA role)."
  value       = aws_iam_policy.app.arn
}

output "env" {
  description = "Lines for .env to use Bedrock and the SageMaker review gate."
  value       = <<-EOT
    SUPPLYGRAPH_LLM_PROVIDER=bedrock
    AWS_REGION=${var.region}
    AWS_PROFILE=${var.aws_profile}
    SUPPLYGRAPH_REVIEW_GATE=sagemaker
    SUPPLYGRAPH_SAGEMAKER_ENDPOINT=${aws_sagemaker_endpoint.review.name}
  EOT
}
