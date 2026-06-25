"""
Evaluate the fine-tuned CloudDash support model.

Loads both the base model and the LoRA-adapted model, then runs them
side by side on test prompts to show the effect of fine-tuning.
"""

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.training.config import ModelConfig

# Test prompts covering different categories
TEST_PROMPTS = [
    "What is CloudDash?",
    "How do I set up alerts in CloudDash?",
    "My CloudDash dashboard is loading very slowly. What can I do?",
    "What are CloudDash's pricing plans?",
    "How do I install the CloudDash Agent on Linux?",
    "I can't log into my CloudDash account. Help!",
    "Does CloudDash support Kubernetes monitoring?",
    "Is there a free trial available?",
    "How do I connect CloudDash to Slack for notifications?",
    "The CloudDash Agent is not sending metrics. How do I troubleshoot?",
]


def build_prompt(question: str) -> str:
    """Build a chat prompt in TinyLlama format."""
    system = (
        "You are CloudDash Support Assistant, a helpful and knowledgeable "
        "customer support agent for CloudDash, a cloud monitoring dashboard "
        "SaaS product. Answer questions accurately, provide step-by-step "
        "instructions when appropriate, and be friendly and professional."
    )
    return (
        f"<|system|>\n{system}</s>\n"
        f"<|user|>\n{question}</s>\n"
        f"<|assistant|>\n"
    )


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 256) -> str:
    """Generate a response from the model."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
        )

    # Decode only the generated tokens (not the prompt)
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated, skip_special_tokens=True)
    return response.strip()


def load_models(model_config: ModelConfig):
    """Load both the base model and the fine-tuned (LoRA) model."""
    print(f"Loading base model: {model_config.base_model}")

    # Determine dtype
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif torch.cuda.is_available():
        dtype = torch.float16
    else:
        dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_config.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        model_config.base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    # Load fine-tuned model (base + LoRA adapter)
    print(f"Loading LoRA adapter: {model_config.output_dir}")
    ft_base = AutoModelForCausalLM.from_pretrained(
        model_config.base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    ft_model = PeftModel.from_pretrained(ft_base, model_config.output_dir)
    ft_model = ft_model.merge_and_unload()  # Merge LoRA weights for faster inference

    return base_model, ft_model, tokenizer


def evaluate():
    """Run evaluation comparing base vs fine-tuned model."""
    config = ModelConfig()

    base_model, ft_model, tokenizer = load_models(config)

    print("\n" + "=" * 80)
    print("EVALUATION: Base Model vs Fine-Tuned Model")
    print("=" * 80)

    for i, question in enumerate(TEST_PROMPTS, 1):
        prompt = build_prompt(question)

        print(f"\n{'─' * 80}")
        print(f"[{i}/{len(TEST_PROMPTS)}] Question: {question}")
        print(f"{'─' * 80}")

        # Base model response
        base_response = generate_response(base_model, tokenizer, prompt)
        print(f"\n  BASE MODEL:")
        for line in base_response.split("\n"):
            print(f"    {line}")

        # Fine-tuned model response
        ft_response = generate_response(ft_model, tokenizer, prompt)
        print(f"\n  FINE-TUNED MODEL:")
        for line in ft_response.split("\n"):
            print(f"    {line}")

    print(f"\n{'=' * 80}")
    print("Evaluation complete.")
    print("=" * 80)


if __name__ == "__main__":
    evaluate()
