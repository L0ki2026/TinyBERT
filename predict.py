"""Run inference with a fine-tuned TinyBERT AG News classifier."""

import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict AG News topic for one or more text inputs."
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="./output/final",
        help="Path to the fine-tuned model directory.",
    )
    parser.add_argument(
        "--text",
        type=str,
        nargs="+",
        help="One or more news headlines/descriptions to classify.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum token sequence length.",
    )
    return parser.parse_args()


def predict(texts: list[str], model_dir: str, max_length: int = 128):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    inputs = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)
        predicted_ids = probabilities.argmax(dim=-1)

    results = []
    for i, text in enumerate(texts):
        label_id = predicted_ids[i].item()
        label = LABEL_NAMES[label_id]
        confidence = probabilities[i][label_id].item()
        results.append(
            {
                "text": text,
                "label": label,
                "label_id": label_id,
                "confidence": confidence,
                "probabilities": {
                    name: probabilities[i][idx].item()
                    for idx, name in enumerate(LABEL_NAMES)
                },
            }
        )
    return results


def main():
    args = parse_args()

    if not args.text:
        args.text = [
            "Wall St. Bears Claw Back Into the Black",
            "Red Sox win the championship in extra innings",
            "Apple reports record quarterly earnings",
            "NASA launches new Mars rover mission",
        ]
        print("No --text provided; running demo examples.\n")

    results = predict(args.text, args.model_dir, args.max_length)

    for result in results:
        print(f"Text:       {result['text']}")
        print(f"Prediction: {result['label']} ({result['confidence']:.2%})")
        print("Probabilities:")
        for label, prob in result["probabilities"].items():
            print(f"  {label:10s} {prob:.2%}")
        print()


if __name__ == "__main__":
    main()
