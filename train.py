"""Fine-tune TinyBERT on AG News for 4-class topic classification."""

import argparse
import os

import evaluate
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "huawei-noah/TinyBERT_General_4L_312D"
DATASET_NAME = "fancyzhx/ag_news"
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]

DEFAULT_TRAIN_SIZE = 2000
DEFAULT_TEST_SIZE = 500


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune TinyBERT on AG News (4-class classification)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output",
        help="Directory to save the fine-tuned model and checkpoints.",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=DEFAULT_TRAIN_SIZE,
        help="Number of training examples to use.",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=DEFAULT_TEST_SIZE,
        help="Number of test examples to use for evaluation.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Per-device training and evaluation batch size.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=5e-5,
        help="Peak learning rate.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum token sequence length.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def load_and_subset_dataset(train_size: int, test_size: int, seed: int):
    
    print("DATASET_NAME being used:", DATASET_NAME)
    dataset = load_dataset(DATASET_NAME)

    train_split = dataset["train"].shuffle(seed=seed).select(range(train_size))
    test_split = dataset["test"].shuffle(seed=seed).select(range(test_size))

    return train_split, test_split


def main():
    args = parse_args()

    print(f"Loading model and tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL_NAMES),
        id2label={i: name for i, name in enumerate(LABEL_NAMES)},
        label2id={name: i for i, name in enumerate(LABEL_NAMES)},
    )

    print(
        f"Loading AG News dataset "
        f"({args.train_size} train / {args.test_size} test examples)..."
    )
    train_dataset, eval_dataset = load_and_subset_dataset(
        args.train_size, args.test_size, args.seed
    )

    def tokenize_batch(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=args.max_length,
        )

    train_dataset = train_dataset.map(tokenize_batch, batched=True)
    eval_dataset = eval_dataset.map(tokenize_batch, batched=True)

    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_metric.compute(
                predictions=predictions, references=labels
            )["accuracy"],
            "f1_macro": f1_metric.compute(
                predictions=predictions,
                references=labels,
                average="macro",
            )["f1"],
        }

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_steps=50,
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()

    final_metrics = trainer.evaluate()
    print("\nFinal evaluation metrics:")
    for key, value in final_metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")

    save_path = os.path.join(args.output_dir, "final")
    trainer.save_model(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"\nModel saved to {save_path}")


if __name__ == "__main__":
    main()
