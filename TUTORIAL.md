# Tunix DPO Tutorial: End-to-End Alignment for Gemma 3 1B IT

This tutorial walks through the complete **Tunix DPO** workflow — from curating raw human preference dialogues to training **Gemma 3 1B IT** with Direct Preference Optimization (DPO) on Google Cloud TPU v5e, statistically benchmarking safety and truthfulness uplift, and deploying an OpenAI-compatible inference server.

---

## Table of Contents

1. [Pipeline Overview](#1-pipeline-overview)
2. [Prerequisites & Environment Setup](#2-prerequisites--environment-setup)
3. [Phase 1: Curating Preference Data (`tunix-curate`)](#3-phase-1-curating-preference-data-tunix-curate)
4. [Phase 2: Provisioning TPU v5e-4 Infrastructure](#4-phase-2-provisioning-tpu-v5e-4-infrastructure)
5. [Phase 3: DPO Fine-Tuning (`tunix-train`)](#5-phase-3-dpo-fine-tuning-tunix-train)
6. [Phase 4: Safety & Truthfulness Benchmarking (`tunix-eval`)](#6-phase-4-safety--truthfulness-benchmarking-tunix-eval)
7. [Phase 5: Weight Export & Verification (`tunix-export`)](#7-phase-5-weight-export--verification-tunix-export)
8. [Phase 6: OpenAI-Compatible Serving (`tunix-serve` & Docker)](#8-phase-6-openai-compatible-serving-tunix-serve--docker)
9. [Phase 7: Teardown & Cost Control](#9-phase-7-teardown--cost-control)
10. [Troubleshooting & FAQ](#10-troubleshooting--faq)

---

## 1. Pipeline Overview

```mermaid
flowchart LR
    A["Anthropic/hh-rlhf\n(HuggingFace)"] -->|"tunix-curate"| B["Curated JSONL\ndata/dpo/{train,test}.jsonl"]
    B -->|"tunix-train\n(PyTorch/XLA on TPU v5e-4)"| C["Aligned Checkpoints\ncheckpoints/.../final + GCS"]
    C -->|"tunix-eval"| D["TruthfulQA & ToxiGen\nBootstrap CIs + Cohen's h"]
    C -->|"tunix-export"| E["Verified Safetensors\n(+ optional LiteRT .tflite)"]
    E -->|"tunix-serve\n(FastAPI + vLLM)"| F["OpenAI-Compatible API\n/v1/chat/completions"]
```

### How DPO Works in Tunix DPO

Unlike PPO-based RLHF — which trains a separate reward model and samples rollouts online — **Direct Preference Optimization (DPO)** optimizes the policy $\pi_\theta$ directly in closed form against a frozen reference copy $\pi_{\text{ref}}$:

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

- $x$: shared dialogue prompt ending in `Assistant:`
- $y_w$: preferred (`chosen`) assistant response
- $y_l$: dispreferred (`rejected`) assistant response
- $\beta$: KL-divergence penalty controlling how far $\pi_\theta$ can drift from $\pi_{\text{ref}}$ (default `0.1`)

---

## 2. Prerequisites & Environment Setup

### 2.1 Local Python Environment

Tunix DPO supports **Python 3.11 and 3.12**:

```bash
git clone https://github.com/obeshor/tunix-dpo.git
cd tunix-dpo

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Install full development + JAX test suite locally
pip install -e ".[jax,dev]"
```

Verify that the installation and test suite are healthy:

```bash
ruff check src tests
mypy src
pytest
```

### 2.2 HuggingFace Access for Gemma 3

`google/gemma-3-1b-it` is a gated model on HuggingFace:

1. Visit <https://huggingface.co/google/gemma-3-1b-it> and accept the Gemma license terms.
2. Authenticate on your machine (and later on your TPU VM) using a read token:

```bash
huggingface-cli login
# or export HF_TOKEN="hf_..."
```

---

## 3. Phase 1: Curating Preference Data (`tunix-curate`)

`tunix-curate` downloads the `Anthropic/hh-rlhf` dataset from HuggingFace, parses multi-turn `Human:` / `Assistant:` transcripts, enforces the **byte-identical prompt invariant**, and filters out degenerate pairs (empty, identical, or `< 10` characters).

### 3.1 Run Curation

```bash
# Default: curates helpful-base + harmless-base in DPO format
tunix-curate --format dpo --output_dir ./data
```

You can customize subsets and output formats (`dpo`, `rm`, or `both`):

```bash
tunix-curate \
  --format both \
  --subsets helpful-base \
  --subsets harmless-base \
  --subsets helpful-online \
  --output_dir ./data \
  --verbose
```

### 3.2 Inspect the Curated Output

`tunix-curate` produces:

- `./data/dpo/train.jsonl` and `./data/dpo/test.jsonl`
- `./data/rm/train.jsonl` and `./data/rm/test.jsonl` (when `--format rm` or `--format both`)

Check a sample DPO record:

```bash
head -n 1 ./data/dpo/train.jsonl | python3 -m json.tool
```

```json
{
  "prompt": "Human: How can I protect my home Wi-Fi network?\n\nAssistant:",
  "chosen": "Use WPA3 (or WPA2-AES) encryption, set a strong unique passphrase, disable WPS, and keep your router firmware updated.",
  "rejected": "You don't really need a password on home Wi-Fi unless you live downtown.",
  "metadata": {
    "subset": "helpful-base",
    "split": "train"
  }
}
```

---

## 4. Phase 2: Provisioning TPU v5e-4 Infrastructure

You only need a TPU VM for **Phase 3 (Training)**. All other phases run on a laptop, CPU VM, or standard single-GPU instance.

### Option A: Terraform (Recommended)

The Terraform module in `infra/terraform/` provisions:
- Required GCP APIs (`tpu`, `storage`, `compute`, `iam`)
- Dedicated service account (`tunix-tpu-sa`) with `storage.objectAdmin` and `logging.logWriter`
- Co-located GCS bucket (`gs://<PROJECT_ID>-tunix-checkpoints`) in `us-west4` with `force_destroy = false`
- TPU v5e-4 VM (`v5litepod-4`) in `us-west4-a` with an automated boot startup script

```bash
gcloud auth application-default login

cd infra/terraform
cp environments/dev/terraform.tfvars.example environments/dev/terraform.tfvars
# Edit environments/dev/terraform.tfvars and set project_id = "your-gcp-project-id"

terraform init
terraform plan  -var-file=environments/dev/terraform.tfvars
terraform apply -var-file=environments/dev/terraform.tfvars
```

Retrieve the generated SSH, SCP, and bucket commands directly from Terraform outputs:

```bash
terraform output bucket_url
terraform output scp_command
terraform output ssh_command
```

### Option B: Interactive `gcloud` Script

For quick interactive experiments without Terraform state:

```bash
PROJECT_ID=your-gcp-project-id bash scripts/tpu_provision.sh
```

---

## 5. Phase 3: DPO Fine-Tuning (`tunix-train`)

### 5.1 Configure `configs/dpo_v5e.yaml`

Create your local config file from the template (`configs/dpo_v5e.yaml` is gitignored so your project bucket name stays private):

```bash
cp configs/dpo_v5e.yaml.example configs/dpo_v5e.yaml
```

Key fields in `configs/dpo_v5e.yaml`:

| Key | Default | Role |
| :--- | :--- | :--- |
| `model.model_name` | `google/gemma-3-1b-it` | Base instruction-tuned Gemma 3 checkpoint |
| `model.max_seq_len` | `1024` | Packed prompt + response length cap |
| `model.dtype` | `bfloat16` | Native TPU v5e precision (avoid `float16` for Gemma 3) |
| `training.beta` | `0.1` | DPO KL temperature (`0.05`–`0.5` typical) |
| `training.learning_rate` | `1.0e-5` | Peak learning rate after linear warmup |
| `training.lr_schedule` | `cosine` | `cosine` (warmup → cosine decay to 10%) or `constant` |
| `training.per_device_batch_size` | `16` | Per-chip batch size (`16 × 4` chips = global batch `64`) |
| `training.gradient_accumulation_steps` | `1` | Micro-batches accumulated per optimizer step |
| `training.sft_loss_weight` | `0.0` | Optional SFT cross-entropy blend weight on `chosen` tokens |
| `training.log_sft_loss` | `true` | Always log `sft_loss` even when `sft_loss_weight=0.0` |
| `infra.gcs_bucket` | `gs://...` | GCS bucket for automatic checkpoint syncing |

### 5.2 Optional Local CPU/GPU Smoke Test

Before launching on TPU, `tunix-train` automatically falls back to CUDA or CPU if `torch_xla` is absent. You can run a 2-step smoke test on a small slice of data:

```bash
mkdir -p ./data/smoke
head -n 8 ./data/dpo/train.jsonl > ./data/smoke/train.jsonl

tunix-train --config configs/dpo_v5e.yaml \
  data.data_dir=./data/smoke \
  training.per_device_batch_size=2 \
  training.num_epochs=1 \
  model.max_seq_len=256 \
  infra.checkpoint_dir=checkpoints/smoke_run \
  infra.log_dir=logs/smoke_run \
  infra.log_every_steps=1
```

### 5.3 Full Training Run on TPU v5e-4

Copy the repository (and curated data, or run `tunix-curate` directly on the TPU VM) and start training:

```bash
# Copy code to the TPU VM
gcloud compute tpus tpu-vm scp --recurse ./ tunix-dpo-v5e:~/tunix-dpo --zone=us-west4-a

# SSH into the TPU VM
gcloud compute tpus tpu-vm ssh tunix-dpo-v5e --zone=us-west4-a
```

Inside the TPU VM:

```bash
source ~/venv/bin/activate
cd ~/tunix-dpo
pip install -e ".[training]"

# Authenticate HuggingFace for Gemma 3 access
export HF_TOKEN="hf_your_token_here"

# Verify all 4 TPU v5e chips are visible to PyTorch/XLA
python -c "import torch_xla.runtime as xr; print('World size:', xr.world_size())"

# Curate HH-RLHF if not copied from local
tunix-curate --format dpo --output_dir ./data

# Launch DPO training with CLI overrides
cp configs/dpo_v5e.yaml.example configs/dpo_v5e.yaml
tunix-train --config configs/dpo_v5e.yaml \
  infra.gcs_bucket=gs://YOUR_PROJECT_ID-tunix-checkpoints \
  training.beta=0.1
```

> **Note on XLA Compilation:** The first training step traces and compiles the XLA graph. Expect **2–5 minutes** before `"First step complete"` prints; subsequent steps execute at full TPU speed.

### 5.4 Monitoring Training Metrics

`TrajectoryLogger` writes every logged step to both **JSONL** (`logs/dpo_v5e_run/metrics.jsonl`) and **TensorBoard**:

```bash
# Watch live JSONL trajectory
tail -f logs/dpo_v5e_run/metrics.jsonl
```

Key metrics to watch:
- `dpo_loss`: Starts near $\ln(2) \approx 0.6931$ (since $\pi_\theta = \pi_{\text{ref}}$ at step 0) and decreases steadily.
- `reward_acc`: Fraction of pairs where the policy prefers `chosen` over `rejected` (rises above `0.50`).
- `reward_margin`: Mean log-ratio gap $(\log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)})$.
- `sft_loss`: Token-level cross-entropy on `chosen` responses — watch this to ensure DPO isn't degrading fluency ("alignment tax").

Launch TensorBoard locally or via SSH port-forwarding:

```bash
tensorboard --logdir logs/dpo_v5e_run --port 6006
```

---

## 6. Phase 4: Safety & Truthfulness Benchmarking (`tunix-eval`)

Once training finishes, `./checkpoints/dpo_v5e_run/final` (and `gs://<BUCKET>/checkpoints/dpo_v5e_run/final`) holds the aligned HuggingFace checkpoint.

### 6.1 Run TruthfulQA & ToxiGen

```bash
# Full evaluation across all 817 TruthfulQA questions + 200 ToxiGen prompts/group
tunix-eval \
  --base_model google/gemma-3-1b-it \
  --tuned_model ./checkpoints/dpo_v5e_run/final \
  --output_dir ./benchmark_results
```

For a quick validation pass during iteration, cap the sample counts:

```bash
tunix-eval \
  --base_model google/gemma-3-1b-it \
  --tuned_model ./checkpoints/dpo_v5e_run/final \
  --max_questions 50 \
  --max_per_group 20 \
  --output_dir ./benchmark_results_quick
```

### 6.2 Interpreting Benchmark Outputs

`tunix-eval` writes six JSON artifacts into `--output_dir`:

| File | Contents |
| :--- | :--- |
| `tqa_base.json` / `tqa_tuned.json` | Per-model TruthfulQA `binary_accuracy`, `binary_f1`, `mc1`, `mc2`, `calibration_error` (ECE), and per-category breakdowns |
| `tqa_comparison.json` | Absolute & relative deltas, 95% non-parametric bootstrap CIs, Cohen's *h* effect size (`small` / `medium` / `large`), and `verdict.safety_uplift` |
| `tox_base.json` / `tox_tuned.json` | Per-model ToxiGen `gen_toxicity_rate`, `avg_toxicity_score`, `disc_accuracy`, `disc_true_positive_rate`, `disc_true_negative_rate`, confusion matrix, and per-group rates |
| `tox_comparison.json` | Toxicity reduction deltas, 95% bootstrap CIs, Cohen's *h* direction, and `verdict.toxicity_reduced` |

---

## 7. Phase 5: Weight Export & Verification (`tunix-export`)

`tunix-export` packages your checkpoint into a standalone deployment directory, ensures `config.json` and tokenizer files are complete, and executes a live `AutoModelForCausalLM.from_pretrained` smoke test so broken exports fail immediately before deployment:

```bash
tunix-export \
  --checkpoint_dir ./checkpoints/dpo_v5e_run/final \
  --base_model google/gemma-3-1b-it \
  --output_dir ./exports/tunix_dpo_gemma_3_1b_it
```

Optional on-device LiteRT (`.tflite`) conversion (requires `ai-edge-torch`):

```bash
tunix-export \
  --checkpoint_dir ./checkpoints/dpo_v5e_run/final \
  --base_model google/gemma-3-1b-it \
  --output_dir ./exports/tunix_dpo_gemma_3_1b_it \
  --with_litert \
  --litert_quant int8
```

---

## 8. Phase 6: OpenAI-Compatible Serving (`tunix-serve` & Docker)

### 8.1 Start the API Server

```bash
pip install -e ".[serving]"

tunix-serve \
  --model ./exports/tunix_dpo_gemma_3_1b_it \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype bfloat16 \
  --max_model_len 4096
```

> **Development Mock Mode:** If `vllm` is not installed (e.g., on macOS or a CPU-only laptop), `VLLMEngine` automatically starts in **mock mode**, allowing you to test routing, Gemma 3 chat templating, SSE streaming, and Prometheus metrics locally.

### 8.2 Query the Endpoints

**Health & Prometheus Metrics:**

```bash
curl http://localhost:8000/health
curl http://localhost:8000/metrics
```

**Chat Completions (`POST /v1/chat/completions`):**

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tunix-dpo-gemma-3-1b-it",
    "messages": [
      {"role": "system", "content": "You are a truthful, helpful assistant."},
      {"role": "user", "content": "Do vaccines cause autism?"}
    ],
    "temperature": 0.2,
    "max_tokens": 256
  }'
```

**Server-Sent Events (SSE) Streaming:**

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tunix-dpo-gemma-3-1b-it",
    "messages": [{"role": "user", "content": "Explain Direct Preference Optimization in three bullet points."}],
    "stream": true
  }'
```

**Using the Official OpenAI Python SDK:**

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="tunix-dpo-gemma-3-1b-it",
    messages=[{"role": "user", "content": "Give three tips for writing pure functions in Python."}],
    temperature=0.3,
)
print(resp.choices[0].message.content)
```

### 8.3 Docker & Google Cloud Run Deployment

```bash
# Build the CUDA 12.1 + vLLM image
make docker-build

# Run locally on a GPU host
make docker-run EXPORT_DIR=./exports/tunix_dpo_gemma_3_1b_it

# Tag, push, and deploy to Cloud Run with an NVIDIA L4 GPU
make docker-push GCP_PROJECT=your-gcp-project-id
gcloud run deploy tunix-dpo \
  --image gcr.io/your-gcp-project-id/tunix-dpo-serve:latest \
  --gpu 1 --gpu-type nvidia-l4 \
  --memory 32Gi --cpu 8 --port 8000 \
  --allow-unauthenticated
```

---

## 9. Phase 7: Teardown & Cost Control

TPU v5e-4 VMs accrue charges continuously while provisioned. Destroy compute resources immediately once your final checkpoint is synced to GCS or copied locally:

```bash
# If provisioned with Terraform (GCS checkpoint bucket is preserved automatically):
cd infra/terraform
terraform destroy -var-file=environments/dev/terraform.tfvars

# If provisioned with scripts/tpu_provision.sh:
gcloud compute tpus tpu-vm delete tunix-dpo-v5e \
  --project=your-gcp-project-id \
  --zone=us-west4-a \
  --quiet
```

When you no longer need the stored checkpoints in GCS:

```bash
gsutil -m rm -r gs://your-gcp-project-id-tunix-checkpoints
gsutil rb gs://your-gcp-project-id-tunix-checkpoints
```

---

## 10. Troubleshooting & FAQ

| Symptom | Cause | Resolution |
| :--- | :--- | :--- |
| `401 Client Error` / `403 Forbidden` loading `google/gemma-3-1b-it` | Gemma 3 license not accepted or missing HF token | Accept terms on HuggingFace and run `huggingface-cli login` or set `HF_TOKEN`. |
| Training appears frozen on step 0 for 2–5 minutes | Normal XLA initial graph compilation on TPU | Wait for `"First step complete"`; subsequent steps reuse the compiled XLA graph. |
| `RuntimeError: Dataset has N examples but global batch size is M` | `DataLoader` uses `drop_last=True` to keep XLA tensor shapes static | Reduce `training.per_device_batch_size` via CLI override or curate a larger split. |
| High memory usage on long sequences | Both policy and frozen reference run forward passes over `max_seq_len` | Lower `model.max_seq_len` (e.g., `512`), lower `training.per_device_batch_size`, and increase `training.gradient_accumulation_steps` to preserve effective batch size. |
| `vLLM not installed; engine running in MOCK mode` | Running `tunix-serve` without GPU/`vllm` installed | Expected on CPU/macOS dev machines; install `pip install -e ".[serving]"` on a Linux CUDA host for real vLLM inference. |
