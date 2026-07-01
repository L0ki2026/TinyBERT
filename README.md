# TinyBERT AG News Classifier

Fine-tune [huawei-noah/TinyBERT_General_4L_312D](https://huggingface.co/huawei-noah/TinyBERT_General_4L_312D) on the [AG News](https://huggingface.co/datasets/ag_news) dataset for 4-class news topic classification.

| Label ID | Topic    |
|----------|----------|
| 0        | World    |
| 1        | Sports   |
| 2        | Business |
| 3        | Sci/Tech |

The default first run uses **2,000 training** and **500 test** examples (a subset of the full AG News splits).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Training

```bash
python train.py
```

This writes checkpoints to `./output/` and the best model to `./output/final/`.

### Common options

```bash
python train.py \
  --train-size 2000 \
  --test-size 500 \
  --epochs 3 \
  --batch-size 16 \
  --learning-rate 5e-5 \
  --output-dir ./output
```

## Prediction

After training, classify text with:

```bash
python predict.py --text "Apple shares rise after earnings beat expectations"
```

Multiple inputs:

```bash
python predict.py \
  --text "Red Sox win in overtime" "Oil prices surge on supply concerns"
```

Run without `--text` to see demo examples.

## Project layout

```
.
├── train.py           # Fine-tuning script
├── predict.py         # Inference script
├── requirements.txt   # Python dependencies
├── README.md
└── .gitignore
```

## Notes

- TinyBERT is a 4-layer, 312-dimensional BERT variant suited for fast CPU/GPU inference.
- Increase `--train-size` and `--test-size` once the pipeline works to use more of AG News (120k train / 7.6k test total).
- A GPU speeds up training but is not required.
