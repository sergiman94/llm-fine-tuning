# LLM Fine-Tuning -- Customer Support Assistant

Fine-tune [TinyLlama 1.1B](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) with LoRA to build a customer support assistant for **CloudDash**, a fictional cloud monitoring SaaS product.

The fine-tuned model learns to answer product questions, troubleshoot common issues, explain pricing, and guide users through setup -- all from a synthetic dataset generated within this project.

---

## Architecture

```
TinyLlama 1.1B (base)
        |
   LoRA Adapter (r=16, alpha=32)
        |
   Fine-tuned on ~200 Q&A pairs
        |
CloudDash Support Assistant
```

The base model's weights stay frozen. LoRA injects small trainable rank-decomposition matrices into the attention layers (`q_proj`, `v_proj`), adding only ~0.5% new parameters. After training, the adapter can be merged back into the base model for serving.

---

## What is LoRA / PEFT?

**PEFT** (Parameter-Efficient Fine-Tuning) is a family of techniques that fine-tune LLMs by training only a small subset of parameters instead of the full model.

**LoRA** (Low-Rank Adaptation) is the most popular PEFT method. It works by:
1. Freezing all original model weights
2. Adding small trainable matrices (rank decompositions) alongside the attention projections
3. Training only these new matrices (~millions of params instead of billions)

Benefits:
- Fine-tune a 1B+ model on a laptop with 8GB RAM
- Training takes minutes instead of hours
- The adapter is tiny (~10 MB vs the full model at ~2 GB)
- Multiple adapters can share the same base model

---

## Training Pipeline

```
generate_dataset.py          train.py                    evaluate.py
        |                        |                           |
   Synthetic Q&A  --->   LoRA fine-tuning  --->   Side-by-side comparison
   (~200 pairs)          (3 epochs, ~5 min)       (base vs fine-tuned)
        |                        |                           |
  data/train.jsonl    models/clouddash-support/        Terminal output
```

---

## Before / After Examples

**Question**: "How do I set up alerts in CloudDash?"

| Base Model | Fine-Tuned Model |
|---|---|
| Generic response about alerts in general, may hallucinate features | Specific step-by-step guide covering threshold alerts, anomaly detection, notification channels (Slack, PagerDuty, email), and muting |

**Question**: "What are CloudDash's pricing plans?"

| Base Model | Fine-Tuned Model |
|---|---|
| May refuse or give a generic SaaS pricing answer | Accurately lists Free ($0, 5 hosts), Pro ($15/host/month), and Enterprise (custom) with feature breakdowns |

**Question**: "The CloudDash Agent is not sending metrics."

| Base Model | Fine-Tuned Model |
|---|---|
| Generic troubleshooting advice | Specific steps: check systemd status, verify API key in agent.yaml, test connectivity to ingest.clouddash.io, check agent logs, restart agent |

---

## Getting Started

### Prerequisites

- Python 3.10+
- 8GB RAM minimum (CPU fine-tuning works, GPU is faster)

### Install

```bash
git clone https://github.com/<your-username>/llm-fine-tuning.git
cd llm-fine-tuning
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run the Full Pipeline

```bash
# Generate data -> Train -> Evaluate (all in one)
python train.py
```

### Run Individual Steps

```bash
# 1. Generate synthetic training data
python train.py --step generate

# 2. Fine-tune with LoRA
python train.py --step train

# 3. Evaluate (compare base vs fine-tuned)
python train.py --step evaluate
```

### Serve the Model

```bash
# Start the FastAPI server
uvicorn src.serving.api:app --host 0.0.0.0 --port 8000

# Test it
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I set up alerts in CloudDash?"}'
```

### Docker

```bash
docker build -t clouddash-support .
docker run -p 8000:8000 clouddash-support
```

---

## Project Structure

```
llm-fine-tuning/
├── src/
│   ├── data/
│   │   └── generate_dataset.py     # Synthetic Q&A generation (~200 pairs)
│   ├── training/
│   │   ├── config.py               # Hyperparameters and paths
│   │   └── train.py                # LoRA fine-tuning with SFTTrainer
│   ├── evaluation/
│   │   └── evaluate.py             # Base vs fine-tuned comparison
│   └── serving/
│       └── api.py                  # FastAPI inference endpoint
├── data/                           # Generated training data (gitignored)
├── models/                         # Fine-tuned LoRA adapter (gitignored)
├── train.py                        # Entry point for the full pipeline
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Hardware Requirements

| Setup | RAM | Time (3 epochs) | Notes |
|---|---|---|---|
| CPU only (laptop) | 8 GB | ~15-30 min | Works fine, just slower |
| GPU (e.g., T4 on Colab) | 16 GB | ~3-5 min | Recommended |
| Apple Silicon (M1/M2/M3) | 8 GB | ~10-15 min | Uses MPS acceleration |

TinyLlama at 1.1B parameters is specifically chosen to be trainable on consumer hardware. The LoRA adapter adds minimal overhead.

---

## Tech Stack

| Component | Library |
|---|---|
| Base Model | TinyLlama 1.1B Chat |
| Fine-Tuning | PEFT (LoRA) |
| Trainer | SFTTrainer (trl) |
| Tokenizer / Model Loading | Hugging Face Transformers |
| Dataset Handling | Hugging Face Datasets |
| Training Backend | PyTorch |
| API Server | FastAPI + Uvicorn |
| Quantization (optional) | bitsandbytes |

---

## Configuration

All training hyperparameters live in `src/training/config.py`:

| Parameter | Value | Description |
|---|---|---|
| LoRA r | 16 | Rank of the decomposition |
| LoRA alpha | 32 | Scaling factor |
| Target modules | q_proj, v_proj | Attention layers to adapt |
| Epochs | 3 | Training epochs |
| Batch size | 4 | Per-device batch size |
| Learning rate | 2e-4 | AdamW learning rate |
| Max seq length | 512 | Maximum token sequence length |

---

## License

MIT
