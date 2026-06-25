"""
Training configuration for CloudDash customer support fine-tuning.

All hyperparameters and paths are defined here for easy experimentation.
"""

from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    """Base model and LoRA adapter settings."""

    base_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    output_dir: str = "models/clouddash-support"
    max_seq_length: int = 512

    # LoRA parameters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )
    lora_bias: str = "none"
    lora_task_type: str = "CAUSAL_LM"


@dataclass
class TrainingConfig:
    """Training hyperparameters for SFTTrainer."""

    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 2
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"
    max_grad_norm: float = 1.0

    # Logging
    logging_steps: int = 10
    save_steps: int = 50
    save_total_limit: int = 2

    # Performance
    fp16: bool = False  # Set True if GPU supports it
    bf16: bool = False  # Set True for Ampere+ GPUs
    gradient_checkpointing: bool = True
    optim: str = "adamw_torch"

    # Misc
    seed: int = 42
    report_to: str = "none"  # Set to "wandb" if you want W&B logging


@dataclass
class DataConfig:
    """Dataset paths and processing."""

    train_file: str = "data/train.jsonl"
    eval_split: float = 0.1  # 10% of data for validation


def get_configs() -> tuple[ModelConfig, TrainingConfig, DataConfig]:
    """Return all config objects."""
    return ModelConfig(), TrainingConfig(), DataConfig()
