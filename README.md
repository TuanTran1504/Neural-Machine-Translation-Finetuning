# Multilingual MT Data Pipeline + SLM Fine-Tuning (OPUS-100)

This repo is a small end-to-end project for **cleaning multilingual parallel data**, **fine-tuning a small translation model (SLM)**, and **evaluating translation quality + consistency**.

It focuses on the parts that actually matter in MT work: data quality, reproducibility, and measurable evaluation (not vibes).

---

## What this project aims to achieve

1. **Prepare higher-quality parallel data** for MT training by filtering noisy/misaligned pairs and deduplicating repeated content.
2. **Fine-tune a small MT model** (MarianMT) on the cleaned dataset for a selected language pair.
3. **Evaluate improvements** using standard MT metrics (BLEU, chrF) plus a consistency signal (number preservation).

---

## Results (en→vi)

Evaluation on **OPUS-100 en-vi test split (n=2000)**:

| Model | BLEU | chrF | Numbers preserved |
|------|------:|-----:|------------------:|
| Baseline `Helsinki-NLP/opus-mt-en-vi` | 20.70 | 36.93 | 98.35% |
| Fine-tuned on cleaned data | **25.94** | **42.39** | **99.10%** |

**Delta:** +5.24 BLEU, +5.46 chrF, +0.75 percentage points number preservation.

---

## Repo structure

```text
.
├── prepare_data.py
├── filters.py
├── dedupe.py
├── mt_utils.py
├── train.py
├── eval_after_training.py
└── outputs/
    ├── stats.json
    ├── clean_train.jsonl
    ├── samples_after.jsonl
    ├── eval_en-vi.json
    └── eval_samples_en-vi.jsonl
