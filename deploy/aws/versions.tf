terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = var.region
  # Never pick up a profile by accident: name the one this module may act with.
  profile = var.aws_profile

  default_tags {
    tags = {
      Project   = "supplygraph"
      ManagedBy = "terraform"
    }
  }
}
