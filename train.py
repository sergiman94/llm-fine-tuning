#!/usr/bin/env python3
"""
Entry point: generate data -> train -> evaluate.

Run the full pipeline:
    python train.py

Or run individual steps:
    python train.py --step generate
    python train.py --step train
    python train.py --step evaluate
"""

import argparse
import sys
import time


def step_generate():
    """Generate synthetic training data."""
    print("\n" + "=" * 60)
    print("STEP 1: Generating training dataset")
    print("=" * 60 + "\n")

    from src.data.generate_dataset import generate_dataset

    output_path = generate_dataset()
    print(f"Dataset saved to: {output_path}")
    return output_path


def step_train():
    """Fine-tune the model with LoRA."""
    print("\n" + "=" * 60)
    print("STEP 2: Fine-tuning with LoRA")
    print("=" * 60 + "\n")

    from src.training.train import train

    model_path = train()
    print(f"Model saved to: {model_path}")
    return model_path


def step_evaluate():
    """Evaluate the fine-tuned model."""
    print("\n" + "=" * 60)
    print("STEP 3: Evaluating fine-tuned model")
    print("=" * 60 + "\n")

    from src.evaluation.evaluate import evaluate

    evaluate()


def main():
    parser = argparse.ArgumentParser(
        description="CloudDash Support Assistant — LLM Fine-Tuning Pipeline"
    )
    parser.add_argument(
        "--step",
        choices=["generate", "train", "evaluate", "all"],
        default="all",
        help="Which pipeline step to run (default: all)",
    )
    args = parser.parse_args()

    start = time.time()

    if args.step in ("generate", "all"):
        step_generate()

    if args.step in ("train", "all"):
        step_train()

    if args.step in ("evaluate", "all"):
        step_evaluate()

    elapsed = time.time() - start
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)
    print(f"\nPipeline completed in {minutes}m {seconds}s")


if __name__ == "__main__":
    main()
