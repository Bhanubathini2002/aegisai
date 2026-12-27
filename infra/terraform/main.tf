# IaC: VPC, RDS Postgres (pgvector), S3, GPU instance for vLLM. `terraform plan` before apply.
terraform { required_providers { aws = { source = "hashicorp/aws", version = "~> 5.0" } } }
variable "region" { default = "us-east-1" }
provider "aws" { region = var.region }
resource "aws_vpc" "aegis" { cidr_block = "10.40.0.0/16"; tags = { Name = "aegisai" } }
resource "aws_db_instance" "postgres" {
  engine = "postgres"; engine_version = "16"; instance_class = "db.r6g.large"
  allocated_storage = 100; db_name = "aegis"; username = "aegis"
  password = var.db_password; skip_final_snapshot = false
  # CREATE EXTENSION vector; runs via migration job after provisioning
}
variable "db_password" { sensitive = true }
resource "aws_s3_bucket" "docs" { bucket_prefix = "aegisai-docs-" }
resource "aws_instance" "vllm_gpu" {
  ami = "ami-0c7217cdde317cfec"          # Deep Learning AMI (region-specific; pin per region)
  instance_type = "g5.2xlarge"           # 1x A10G 24GB for vLLM serving
  tags = { Name = "aegisai-vllm" }
  user_data = <<-EOT
    #!/bin/bash
    docker run -d --gpus all -p 8000:8000 vllm/vllm-openai:latest \
      --model Qwen/Qwen2.5-7B-Instruct --enable-prefix-caching \
      --speculative-model Qwen/Qwen2.5-0.5B-Instruct --num-speculative-tokens 5
  EOT
}
output "gpu_public_ip" { value = aws_instance.vllm_gpu.public_ip }
