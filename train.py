import argparse
import os
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments, Seq2SeqTrainer,
)
from sacrebleu import corpus_bleu, corpus_chrf
import torch

PAIR_TO_MODEL = {
    "en-vi": "Helsinki-NLP/opus-mt-en-vi",
    "en-ja": "Helsinki-NLP/opus-mt-en-jap",
}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", choices=["en-vi", "en-ja"], required=True)
    p.add_argument("--data", default="outputs/clean_train_vi.jsonl")
    p.add_argument("--out", default="outputs/finetuned_marian")
    p.add_argument("--max_train_samples", type=int, default=20000)
    p.add_argument("--max_eval_samples", type=int, default=2000)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max_src_len", type=int, default=128)
    p.add_argument("--max_tgt_len", type=int, default=128)
    return p.parse_args()

def main():
    args = parse_args()
    src_lang, tgt_lang = args.pair.split("-")
    model_name = PAIR_TO_MODEL[args.pair]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = (device == "cuda")

    ds = load_dataset("json", data_files=args.data, split="train")
    ds = ds.filter(lambda x: x["src_lang"] == src_lang and x["tgt_lang"] == tgt_lang)
    ds = ds.shuffle(seed=7)

    # Cap samples so this finishes in human time
    total_needed = args.max_train_samples + args.max_eval_samples
    if total_needed and len(ds) > total_needed:
        ds = ds.select(range(total_needed))

    split = ds.train_test_split(test_size=min(args.max_eval_samples, max(1, int(0.1 * len(ds)))), seed=7)
    train_ds, eval_ds = split["train"], split["test"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    def preprocess(batch):
        model_inputs = tokenizer(
            batch["src"],
            max_length=args.max_src_len,
            truncation=True,
        )
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                batch["tgt"],
                max_length=args.max_tgt_len,
                truncation=True,
            )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_tok = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    eval_tok = eval_ds.map(preprocess, batched=True, remove_columns=eval_ds.column_names)

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        # Replace -100 so we can decode
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        pred_str = tokenizer.batch_decode(preds, skip_special_tokens=True)
        label_str = tokenizer.batch_decode(labels, skip_special_tokens=True)

        bleu = corpus_bleu(pred_str, [label_str]).score
        chrf = corpus_chrf(pred_str, [label_str]).score
        return {"bleu": bleu, "chrf": chrf}

    out_dir = os.path.join(args.out, args.pair)
    training_args = Seq2SeqTrainingArguments(
        output_dir=out_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        num_train_epochs=args.epochs,
        predict_with_generate=True,
        fp16=fp16,
        logging_steps=100,
        eval_strategy="steps",
        eval_steps=500,
        save_steps=500,
        save_total_limit=2,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)

    print(f"Saved fine-tuned model to: {out_dir}")

if __name__ == "__main__":
    main()