# A local Kubernetes environment for SupplyGraph: kind cluster, image, namespace with the
# "restricted" Pod Security Standard, generated secrets, and the Helm release.
# Credentials come from the cluster resource, never from ~/.kube/config, so this module
# cannot act on another cluster. See deploy/README.md and docs/adr/0022.

resource "kind_cluster" "this" {
  name            = var.cluster_name
  node_image      = var.node_image
  wait_for_ready  = true
  kubeconfig_path = "${path.module}/kubeconfig"

  kind_config {
    kind        = "Cluster"
    api_version = "kind.x-k8s.io/v1alpha4"
    node {
      role = "control-plane"
    }
  }
}

locals {
  image     = "${var.image_repository}:${var.image_tag}"
  chart_dir = "${path.module}/../helm/supplygraph"
  # The helm provider does not see edits to a local chart; a changed checksum forces an upgrade.
  chart_checksum = sha1(join("", [for f in sort(fileset(local.chart_dir, "**")) : filesha1("${local.chart_dir}/${f}")]))
}

provider "kubernetes" {
  host                   = kind_cluster.this.endpoint
  client_certificate     = kind_cluster.this.client_certificate
  client_key             = kind_cluster.this.client_key
  cluster_ca_certificate = kind_cluster.this.cluster_ca_certificate
}

provider "helm" {
  kubernetes = {
    host                   = kind_cluster.this.endpoint
    client_certificate     = kind_cluster.this.client_certificate
    client_key             = kind_cluster.this.client_key
    cluster_ca_certificate = kind_cluster.this.cluster_ca_certificate
  }
}

# kind nodes cannot pull a locally built image: copy it in (needs the kind CLI).
resource "terraform_data" "image" {
  triggers_replace = [kind_cluster.this.id, local.image, var.image_id]

  provisioner "local-exec" {
    command = "kind load docker-image ${local.image} --name ${kind_cluster.this.name}"
  }
}

resource "kubernetes_namespace_v1" "this" {
  metadata {
    name = var.namespace
    labels = {
      # Every pod of the release must pass the "restricted" profile, or it is not admitted.
      "pod-security.kubernetes.io/enforce"         = "restricted"
      "pod-security.kubernetes.io/enforce-version" = "latest"
    }
  }
}

resource "random_password" "api_token" {
  length  = 40
  special = false
}

resource "random_password" "neo4j" {
  length  = 32
  special = false
}

resource "kubernetes_secret_v1" "api_token" {
  metadata {
    name      = "supplygraph-api-token"
    namespace = kubernetes_namespace_v1.this.metadata[0].name
  }
  data = {
    api-token = random_password.api_token.result
  }
}

resource "kubernetes_secret_v1" "neo4j" {
  count = var.bundle_neo4j ? 1 : 0
  metadata {
    name      = "supplygraph-neo4j"
    namespace = kubernetes_namespace_v1.this.metadata[0].name
  }
  data = {
    password   = random_password.neo4j.result
    NEO4J_AUTH = "neo4j/${random_password.neo4j.result}"
  }
}

resource "helm_release" "supplygraph" {
  name      = var.release_name
  namespace = kubernetes_namespace_v1.this.metadata[0].name
  chart     = local.chart_dir
  wait      = true
  timeout   = 600

  values = [yamlencode({
    chartChecksum = local.chart_checksum
    image         = { repository = var.image_repository, tag = var.image_tag, pullPolicy = "IfNotPresent" }
    api           = { token = { existingSecret = kubernetes_secret_v1.api_token.metadata[0].name } }
    pipeline = {
      suspend   = var.pipeline_suspended
      loadGraph = var.bundle_neo4j
    }
    neo4j = {
      bundled = {
        enabled = var.bundle_neo4j
        auth    = { existingSecret = var.bundle_neo4j ? kubernetes_secret_v1.neo4j[0].metadata[0].name : "" }
      }
    }
  })]

  depends_on = [terraform_data.image]
}
