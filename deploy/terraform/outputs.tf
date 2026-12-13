output "kubeconfig" {
  description = "Kubeconfig of the cluster this module created (export KUBECONFIG=...)."
  value       = kind_cluster.this.kubeconfig_path
}

output "context" {
  value = "kind-${kind_cluster.this.name}"
}

output "namespace" {
  value = kubernetes_namespace_v1.this.metadata[0].name
}

output "api_token" {
  description = "Bearer token for analyst decisions (terraform output -raw api_token)."
  value       = random_password.api_token.result
  sensitive   = true
}

output "port_forward" {
  value = "kubectl --kubeconfig ${kind_cluster.this.kubeconfig_path} --context kind-${kind_cluster.this.name} -n ${var.namespace} port-forward svc/${var.release_name}-supplygraph 8000:80"
}
