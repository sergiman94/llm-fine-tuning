"""
FastAPI inference endpoint for the CloudDash support assistant.

Loads the fine-tuned TinyLlama model with LoRA adapter and serves
responses via a REST API.

Run:
    uvicorn src.serving.api:app --host 0.0.0.0 --port 8000
"""

import os
from contextlib import asynccontextmanager

import torch
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_MODEL = os.getenv("BASE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
MODEL_PATH = os.getenv("MODEL_PATH", "models/clouddash-support")

SYSTEM_PROMPT = (
    "You are CloudDash Support Assistant, a helpful and knowledgeable "
    "customer support agent for CloudDash, a cloud monitoring dashboard "
    "SaaS product. Answer questions accurately, provide step-by-step "
    "instructions when appropriate, and be friendly and professional."
)

# ---------------------------------------------------------------------------
# Global model references (loaded at startup)
# ---------------------------------------------------------------------------
model = None
tokenizer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, clean up on shutdown."""
    global model, tokenizer
    print(f"Loading base model: {BASE_MODEL}")
    print(f"Loading LoRA adapter: {MODEL_PATH}")

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif torch.cuda.is_available():
        dtype = torch.float16
    else:
        dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    if os.path.exists(MODEL_PATH):
        model = PeftModel.from_pretrained(base, MODEL_PATH)
        model = model.merge_and_unload()
        print("LoRA adapter loaded and merged.")
    else:
        print(f"Warning: {MODEL_PATH} not found. Using base model only.")
        model = base

    model.eval()
    print("Model ready.")

    yield

    # Cleanup
    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title="CloudDash Support Assistant API",
    description="Fine-tuned LLM endpoint for CloudDash customer support.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The customer support question to answer.",
        json_schema_extra={"examples": ["How do I set up alerts in CloudDash?"]},
    )
    max_tokens: int = Field(
        default=256,
        ge=16,
        le=1024,
        description="Maximum number of tokens to generate.",
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Sampling temperature.",
    )


class ChatResponse(BaseModel):
    question: str
    answer: str
    model: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Answer a customer support question."""
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    prompt = (
        f"<|system|>\n{SYSTEM_PROMPT}</s>\n"
        f"<|user|>\n{request.question}</s>\n"
        f"<|assistant|>\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=request.max_tokens,
            temperature=request.temperature,
            top_p=0.9,
            do_sample=request.temperature > 0,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
        )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()

    return ChatResponse(
        question=request.question,
        answer=answer,
        model=MODEL_PATH if os.path.exists(MODEL_PATH) else BASE_MODEL,
    )


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "base_model": BASE_MODEL,
        "adapter": MODEL_PATH,
    }
