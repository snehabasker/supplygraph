variable "cluster_name" {
  description = "kind cluster name; the kubeconfig context is kind-<name>. Use a dedicated cluster."
  type        = string
  default     = "supplygraph"
}

variable "node_image" {
  description = "kindest/node image (Kubernetes version). Null: the provider's default."
  type        = string
  default     = null
}

variable "image_repository" {
  description = "SupplyGraph image, built locally (docker build -t supplygraph:<tag> .)."
  type        = string
  default     = "supplygraph"
}

variable "image_tag" {
  type    = string
  default = "0.9.0"
}

variable "image_id" {
  description = "docker image inspect -f '{{.Id}}' of the image. A new id reloads it into the cluster."
  type        = string
  default     = ""
}

variable "namespace" {
  type    = string
  default = "supplygraph"
}

variable "release_name" {
  type    = string
  default = "sg"
}

variable "bundle_neo4j" {
  description = "Run Neo4j in the release (needs about 1.5 GiB more memory)."
  type        = bool
  default     = true
}

variable "pipeline_suspended" {
  description = "Keep the nightly CronJob suspended: on a dev cluster, run it by hand."
  type        = bool
  default     = true
}
