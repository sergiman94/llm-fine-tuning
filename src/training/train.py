"""
Fine-tune TinyLlama with LoRA for CloudDash customer support.

Uses PEFT (LoRA) + SFTTrainer from the trl library for parameter-efficient
fine-tuning that can run on a laptop with 8GB RAM.
"""

import sys
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
)
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

from src.training.config import get_configs


def load_base_model(model_config):
    """Load the base model and tokenizer."""
    print(f"Loading base model: {model_config.base_model}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_config.base_model,
        trust_remote_code=True,
    )
    # TinyLlama uses the Llama tokenizer; ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Determine dtype based on available hardware
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif torch.cuda.is_available():
        dtype = torch.float16
    else:
        dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_config.base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    # Enable gradient checkpointing for memory efficiency
    model.config.use_cache = False

    return model, tokenizer


def apply_lora(model, model_config):
    """Apply LoRA adapter to the model."""
    print(
        f"Applying LoRA (r={model_config.lora_r}, alpha={model_config.lora_alpha})"
    )

    lora_config = LoraConfig(
        r=model_config.lora_r,
        lora_alpha=model_config.lora_alpha,
        lora_dropout=model_config.lora_dropout,
        target_modules=model_config.lora_target_modules,
        bias=model_config.lora_bias,
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model


def load_training_data(data_config, tokenizer):
    """Load and prepare the training dataset."""
    print(f"Loading dataset from {data_config.train_file}")

    if not Path(data_config.train_file).exists():
        print(f"Error: {data_config.train_file} not found. Run dataset generation first.")
        sys.exit(1)

    dataset = load_dataset("json", data_files=data_config.train_file, split="train")

    # Split into train and eval
    split = dataset.train_test_split(test_size=data_config.eval_split, seed=42)
    train_dataset = split["train"]
    eval_dataset = split["test"]

    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Eval samples:  {len(eval_dataset)}")

    return train_dataset, eval_dataset


def formatting_func(example):
    """Format a single example into the TinyLlama chat template.

    TinyLlama uses the ChatML-like format:
      <|system|>\n{system}</s>\n<|user|>\n{user}</s>\n<|assistant|>\n{assistant}</s>
    """
    messages = example["messages"]
    text = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            text += f"<|system|>\n{content}</s>\n"
        elif role == "user":
            text += f"<|user|>\n{content}</s>\n"
        elif role == "assistant":
            text += f"<|assistant|>\n{content}</s>\n"
    return text


def train():
    """Run the full training pipeline."""
    model_config, training_config, data_config = get_configs()

    # 1. Load model and tokenizer
    model, tokenizer = load_base_model(model_config)

    # 2. Apply LoRA
    model = apply_lora(model, model_config)

    # 3. Load data
    train_dataset, eval_dataset = load_training_data(data_config, tokenizer)

    # 4. Set up training arguments
    training_args = TrainingArguments(
        output_dir=model_config.output_dir,
        num_train_epochs=training_config.num_train_epochs,
        per_device_train_batch_size=training_config.per_device_train_batch_size,
        gradient_accumulation_steps=training_config.gradient_accumulation_steps,
        learning_rate=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
        warmup_ratio=training_config.warmup_ratio,
        lr_scheduler_type=training_config.lr_scheduler_type,
        max_grad_norm=training_config.max_grad_norm,
        logging_steps=training_config.logging_steps,
        save_steps=training_config.save_steps,
        save_total_limit=training_config.save_total_limit,
        fp16=training_config.fp16,
        bf16=training_config.bf16,
        gradient_checkpointing=training_config.gradient_checkpointing,
        optim=training_config.optim,
        seed=training_config.seed,
        report_to=training_config.report_to,
        eval_strategy="steps",
        eval_steps=training_config.save_steps,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    # 5. Set up response template for completion-only training
    # The model should only learn to predict the assistant's response
    response_template = "<|assistant|>\n"
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
    )

    # 6. Create trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        formatting_func=formatting_func,
        data_collator=collator,
        max_seq_length=model_config.max_seq_length,
    )

    # 7. Train
    print("\n--- Starting training ---\n")
    trainer.train()

    # 8. Save the LoRA adapter
    print(f"\nSaving LoRA adapter to {model_config.output_dir}")
    trainer.model.save_pretrained(model_config.output_dir)
    tokenizer.save_pretrained(model_config.output_dir)

    print("\nTraining complete!")
    return model_config.output_dir


if __name__ == "__main__":
    train()
