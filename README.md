# Tunix DPO

End-to-end Direct Preference Optimization (DPO) alignment pipeline for **Gemma 3 1B IT**:
**HH-RLHF curation → TPU v5e training → TruthfulQA & ToxiGen benchmarking → vLLM OpenAI-compatible serving**

[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%E2%80%933.12-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![PyTorch / XLA](https://img.shields.io/badge/PyTorch%2FXLA-2.4+-ee4c2c)](https://github.com/pytorch/xla)
[![JAX](https://img.shields.io/badge/JAX-0.4.30+-orange)](https://github.com/google/jax)
[![Gemma 3](https://img.shields.io/badge/model-gemma--3--1b--it-purple)](https://huggingface.co/google/gemma-3-1b-it)

Five command-line tools — `tunix-curate`, `tunix-train`, `tunix-eval`, `tunix-export`, and `tunix-serve` — covering the full alignment lifecycle from raw preference dialogues to a live, observable OpenAI-compatible API.

> 📖 **New to Tunix DPO?** Read the step-by-step walkthrough in **[TUTORIAL.md](TUTORIAL.md)** for full instructions covering data curation, TPU provisioning, hyperparameter overrides, benchmark analysis, and production deployment.

---

## Quick Start

```bash
# 1. Create a virtual environment & install
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"

# 2. Curate the Anthropic HH-RLHF dataset into DPO preference pairs
tunix-curate --format dpo --output_dir ./data

# 3. Prepare training configuration
cp configs/dpo_v5e.yaml.example configs/dpo_v5e.yaml

# 4. Train DPO on a Google Cloud TPU v5e-4 VM (us-west4-a)
gcloud compute tpus tpu-vm scp --recurse ./ tunix-dpo-v5e:~/tunix-dpo --zone=us-west4-a
gcloud compute tpus tpu-vm ssh tunix-dpo-v5e --zone=us-west4-a
# On the TPU VM:
cd ~/tunix-dpo
source ~/venv/bin/activate
pip install -e ".[training]"
pip install "torch>=2.4" "torch_xla[tpu]>=2.4" \
  -f https://storage.googleapis.com/libtpu-releases/index.html
python -c "import torch_xla.runtime as xr; print(xr.world_size(), 'TPU devices')"
cp configs/dpo_v5e.yaml.example configs/dpo_v5e.yaml
tunix-train --config configs/dpo_v5e.yaml \
            infra.gcs_bucket=gs://YOUR_PROJECT_ID-tunix-checkpoints

# 5. Benchmark aligned checkpoint vs. base model (TruthfulQA + ToxiGen)
tunix-eval --base_model google/gemma-3-1b-it \
           --tuned_model ./checkpoints/dpo_v5e_run/final \
           --output_dir ./benchmark_results

# 6. Export & verify inference-ready HuggingFace safetensors
tunix-export --checkpoint_dir ./checkpoints/dpo_v5e_run/final \
             --base_model google/gemma-3-1b-it \
             --output_dir ./exports/tunix_dpo_gemma_3_1b_it

# 7. Serve via OpenAI-compatible API (vLLM on GPU, automatic mock mode on CPU)
tunix-serve --model ./exports/tunix_dpo_gemma_3_1b_it --port 8000
```

---

## Project Layout

```text
tunix-dpo/
├── src/tunix_dpo/
│   ├── data/         # parser.py, formatter.py, curate.py (tunix-curate)
│   ├── training/     # config.py, losses.py (JAX), dataset.py, optimizer.py, logger.py, train.py (tunix-train)
│   ├── evaluation/   # stats.py, truthfulqa.py, toxigen.py, compare.py, runner.py (tunix-eval)
│   └── serving/      # schemas.py, metrics.py, engine.py, export.py (tunix-export), server.py (tunix-serve)
├── configs/
│   └── dpo_v5e.yaml.example   # Canonical TPU v5e-4 training configuration template
├── infra/terraform/           # GCP Terraform module (TPU v5e-4 VM, GCS bucket, IAM SA)
├── scripts/
│   └── tpu_provision.sh       # Interactive gcloud TPU v5e-4 provisioner
├── tests/
│   ├── unit/                  # Fast, pure CPU unit tests (no GPU or network required)
│   └── integration/           # End-to-end curation & benchmark comparison tests
├── Dockerfile                 # CUDA + vLLM OpenAI-compatible inference image
├── Makefile                   # Common dev, pipeline, and Docker targets
├── pyproject.toml             # Package metadata, optional dependency groups, ruff/mypy/pytest config
├── TUTORIAL.md                # Comprehensive end-to-end tutorial
└── README.md
```

---

## Five CLI Commands

| Command | Phase | Description |
| :--- | :--- | :--- |
| `tunix-curate` | **1. Data** | Download `Anthropic/hh-rlhf`, parse multi-turn dialogues, filter invalid pairs, and write DPO and/or Reward Model JSONL files. |
| `tunix-train` | **2. Training** | Fine-tune `google/gemma-3-1b-it` with DPO (plus optional SFT loss blending & gradient accumulation) on TPU v5e via PyTorch/`torch_xla`, logging metrics to JSONL + TensorBoard. |
| `tunix-eval` | **3. Evaluation** | Score base vs. tuned models on **TruthfulQA** (Binary MC, MC1, MC2, ECE) and **ToxiGen** (generation toxicity & discrimination TPR/TNR), with 95% bootstrap CIs and Cohen's *h*. |
| `tunix-export` | **4. Export** | Package and smoke-verify HuggingFace `safetensors` checkpoints (with legacy Orbax conversion support and optional LiteRT `.tflite` export). |
| `tunix-serve` | **5. Serving** | Launch a FastAPI + vLLM inference server exposing `/v1/chat/completions` (sync & SSE streaming), `/v1/completions`, `/health`, and Prometheus `/metrics`. |

---

## Installation Extras

Install only the dependency groups required for your environment:

| Extra | Command | Purpose |
| :--- | :--- | :--- |
| *Core* | `pip install -e .` | Data curation, config loading, Pydantic schemas, pure statistical helpers |
| `training` | `pip install -e ".[training]"` | PyTorch, `torch-xla` (Linux), and `tensorboardX` for TPU/GPU/CPU training |
| `jax` | `pip install -e ".[jax]"` | Pure JAX/Optax loss and schedule implementations for fast CI unit testing |
| `serving` | `pip install -e ".[serving]"` | FastAPI, Uvicorn, `safetensors`, and `vLLM` (Linux/GPU) |
| `eval` | `pip install -e ".[eval]"` | Pandas and Matplotlib for offline benchmark analysis |
| `dev` | `pip install -e ".[dev]"` | `pytest`, `pytest-cov`, `ruff`, `mypy`, `types-PyYAML`, `pre-commit` |
| `all` | `pip install -e ".[all]"` | Full development, training, JAX, evaluation, and serving stack |

---

## Model & Infrastructure Choices

- **Model (`google/gemma-3-1b-it`):** Text-only 1B-parameter instruction-tuned Gemma 3 model with a 32K context window, loaded via `AutoModelForCausalLM` in `transformers >= 4.50`. Because Gemma 3 has no upstream Flax port, `tunix-train` executes on TPU using **PyTorch + `torch_xla`** (compiling to the same XLA backend as JAX), while `tunix_dpo.training.losses` retains a pure JAX reference implementation for fast algorithmic testing.
- **Accelerator (`v5litepod-4` / TPU v5e-4):** 4 TPU v5e chips in `us-west4-a` (Google Cloud's canonical v5e zone), providing ample HBM in `bfloat16` to hold both the trainable policy and the frozen reference model alongside activations.
- **Infrastructure (`infra/terraform/`):** Provisions the TPU v5e-4 VM, a co-located `us-west4` GCS checkpoint bucket (`force_destroy = false` to protect trained weights), and least-privilege IAM bindings.

---

## Architecture Invariants

- **Pure-vs-Impure Separation:** Pure algorithmic modules (`parser.py`, `formatter.py`, `losses.py`, `stats.py`, `truthfulqa.py`, `compare.py`, `schemas.py`, `metrics.py`) perform zero I/O and require no GPU or network access, enabling sub-10-second CI testing.
- **DPO Prompt Invariant:** `parse_dialogue` enforces that the prompt prefix is byte-identical between `chosen` and `rejected` continuations; mismatched or degenerate pairs (`< 10` characters or identical responses) are filtered out during curation.
- **Causal Shift & Response-Only Masking:** Both the JAX (`losses.py`) and PyTorch (`train.py`) DPO/SFT losses shift `logits[:, :-1, :]` against `labels[:, 1:]` and `mask[:, 1:]` so only response tokens contribute to log-probabilities. Token IDs are packed as `int64` (required by PyTorch embedding backward passes) while masks stay `int32`.
- **Frozen Reference Policy:** `tunix-train` freezes all `ref_model` parameters (`requires_grad_(False)` under `torch.no_grad()`), and `losses.dpo_loss` applies `jax.lax.stop_gradient` so gradients flow exclusively through the policy model.
- **Local-First Checkpointing:** Checkpoints are always serialized locally with `safe_serialization=True` first and then synced to `gs://` via `gsutil` when a GCS bucket is configured, avoiding POSIX path pitfalls with `gs://` URIs.

---

## Development & Verification

```bash
make test-unit            # Run pure unit tests
make test-integration     # Run curation & comparison integration tests
make test                 # Run full test suite
make lint                 # Run ruff linter across src/ and tests/
make type                 # Run mypy static type checks on src/
```

---

## Docker & Cloud Run Deployment

```bash
# Build CUDA + vLLM serving container
make docker-build

# Run locally with NVIDIA GPU passthrough
make docker-run EXPORT_DIR=./exports/tunix_dpo_gemma_3_1b_it

# Push to Google Container Registry and deploy on Cloud Run (NVIDIA L4 GPU)
make docker-push GCP_PROJECT=my-gcp-project
gcloud run deploy tunix-dpo \
  --image gcr.io/my-gcp-project/tunix-dpo-serve:latest \
  --gpu 1 --gpu-type nvidia-l4 \
  --memory 32Gi --cpu 8 --port 8000 \
  --allow-unauthenticated
```

---

## ⚠️ Important: TPU Cleanup

To prevent ongoing compute charges once training completes, **always tear down the TPU VM**:

```bash
# If provisioned via Terraform (preserves your GCS checkpoint bucket):
cd infra/terraform
terraform destroy -var-file=environments/dev/terraform.tfvars

# Or if provisioned via gcloud / scripts/tpu_provision.sh:
gcloud compute tpus tpu-vm delete tunix-dpo-v5e --zone=us-west4-a --quiet
```