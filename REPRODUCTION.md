# Reproducing MTP on a Single Consumer GPU

This guide documents how to reproduce **"Multi-Token Prediction via Self-Distillation"** ([arXiv 2602.06019](https://arxiv.org/abs/2602.06019)) on a single consumer GPU. The original paper used 4x NVIDIA GH200 with Llama-3.1-8B — we adapted it for **Llama-3.2-1B on 1x RTX 5090 (32GB)**.

Trained model available on HuggingFace: [celestialcreator/Llama-3.2-1B-MTP-k8](https://huggingface.co/celestialcreator/Llama-3.2-1B-MTP-k8)

## Prerequisites

- NVIDIA GPU with 24GB+ VRAM (RTX 3090/4090/5090)
- Docker + Kubernetes (or just Docker)
- HuggingFace account with Llama access

## Step 1: Build Docker Image

```bash
docker build -t mtp-lm:latest -f Dockerfile.mtp .

# For k8s with local registry:
docker tag mtp-lm:latest localhost:5000/mtp-lm:latest
docker push localhost:5000/mtp-lm:latest
```

The Dockerfile handles:
- CUDA 12.8 base (needed for RTX 5090 / Blackwell sm_120)
- PyTorch nightly with cu128
- attention-gym, lm-evaluation-harness (MTP fork), mtp-lm itself
- All Python dependencies

## Step 2: Prepare Data & Model

```bash
# Using k8s:
kubectl apply -f k8s/job-mtp-prep.yaml

# Or manually in Docker:
docker run --rm -v /path/to/workspace:/workspace mtp-lm:latest bash -c "
  litgpt download meta-llama/Llama-3.2-1B --access_token YOUR_TOKEN
  python3 scripts/add_mtp_tokens.py  # adds 32 MTP special tokens
  python3 scripts/p2p_tokenizer.py   # tokenize MetaMathQA
"
```

This downloads Llama-3.2-1B, adds 32 MTP special tokens (vocabulary 128256 → 128288), and tokenizes MetaMathQA into Parquet format.

## Step 3: Train

```bash
# Using k8s:
kubectl apply -f k8s/job-mtp-train.yaml

# Or manually:
python3 -u litgpt/pretrain.py \
  --config config_hub/pretrain/ss_llama32_1b_single_gpu.yaml \
  --singleshot.k_toks=8 \
  --singleshot.hard_teacher_supervision=false \
  --singleshot.hard_self_teacher_supervision=false \
  --wandb.entity=null \
  --wandb.project=mtp-lm
```

**Key adaptations for single GPU:**

| Parameter | Paper | Ours |
|-----------|-------|------|
| k_toks | Randomized 2-16 | Fixed 8 |
| micro_batch_size | 32 | 8 |
| global_batch_size | 128 | 64 |
| mask_region_ct | 5 | 1 |
| rollout_multiplier | 4 | 2 |
| Training tokens | 2B | 500M |

Training takes ~17 hours on RTX 5090 for 48,828 steps.

## Step 4: Convert Checkpoint

```bash
python3 scripts/convert_checkpoint.py /path/to/checkpoint /path/to/hf_output
mv /path/to/hf_output/model.pth /path/to/hf_output/pytorch_model.bin
cp /path/to/checkpoint/tokenizer*.json /path/to/hf_output/
cp /path/to/checkpoint/special_tokens_map.json /path/to/hf_output/
cp /path/to/checkpoint/generation_config.json /path/to/hf_output/
```

## Step 5: Evaluate

```bash
# Baseline (original model, standard AR)
python3 -m lm_eval run \
  --config config_hub/lm_eval/our_baseline.yaml \
  --tasks gsm8k_cot --num_fewshot 8

# MTP k=1 (quality check)
python3 -m lm_eval run \
  --config config_hub/lm_eval/our_mtp_k1.yaml \
  --tasks gsm8k_cot --num_fewshot 8

# MTP k=8 + ConfAdapt 90% (speedup test)
python3 -m lm_eval run \
  --config config_hub/lm_eval/our_mtp_k8_ca90.yaml \
  --tasks gsm8k_cot --num_fewshot 8
```

## Results

| Configuration | GSM8K Exact Match (flexible) | Throughput |
|---|---|---|
| Baseline (Llama-3.2-1B) | 7.13% | ~1.5 s/sample |
| MTP k=1 | 5.23% | ~2.4 s/sample |
| MTP k=8 + ConfAdapt 90% | 5.08% | ~1.3 s/sample (1.8x faster) |

## Patches Applied

### 1. Single-GPU checkpoint fix (`litgpt/parquet_dataset.py`)

The original `state_dict()` calls `torch.distributed.all_reduce()` which fails on single GPU. We added:

```python
if torch.distributed.is_initialized():
    torch.distributed.all_reduce(global_buffer, op=torch.distributed.ReduceOp.SUM)
```

### 2. W&B configuration

Default W&B config points to the paper authors' organization. Override:

```bash
--wandb.entity=null --wandb.project=your-project
```

### 3. Supervision flags

Both `hard_teacher_supervision` and `hard_self_teacher_supervision` default to True but are mutually exclusive. For soft teacher distillation:

```bash
--singleshot.hard_teacher_supervision=false
--singleshot.hard_self_teacher_supervision=false
```

## Files Added

- `Dockerfile.mtp` — Container image
- `k8s/job-mtp-prep.yaml` — Data preparation Job
- `k8s/job-mtp-train.yaml` — Training Job
- `k8s/job-mtp-eval.yaml` — Evaluation Job
- `config_hub/pretrain/ss_llama32_1b_single_gpu.yaml` — Training config
- `config_hub/lm_eval/our_*.yaml` — Evaluation configs
- `scripts/convert_checkpoint.py` — Checkpoint converter
