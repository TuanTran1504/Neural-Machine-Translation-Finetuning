import argparse
import json
import os
import re
from typing import List, Dict

import torch
from tqdm import tqdm
from datasets import load_dataset
from sacrebleu import corpus_bleu, corpus_chrf
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


PAIR_TO_LANGS = {
    "en-ja": ("en", "ja", "en-ja"),
    "en-vi": ("en", "vi", "en-vi"),
}

NUM_RE = re.compile(r"\d+")


def extract_numbers(text: str) -> List[str]:
    # Simple digit extraction. Good enough to catch “lost numbers”.
    return NUM_RE.findall(text)


def load_terms(path: str) -> List[str]:
    # One term per line, blank lines ignored.
    if not path:
        return []
    terms = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if t and not t.startswith("#"):
                terms.append(t)
    return terms


def check_numbers_preserved(src: str, hyp: str) -> Dict:
    src_nums = extract_numbers(src)
    hyp_nums = extract_numbers(hyp)
    missing = [n for n in src_nums if n not in hyp_nums]
    return {
        "src_numbers": src_nums,
        "hyp_numbers": hyp_nums,
        "missing_numbers": missing,
        "ok": len(missing) == 0,
    }


def check_terms_preserved(src: str, hyp: str, terms: List[str]) -> Dict:
    # If a term appears in the source, we expect it to appear in the hypothesis.
    # This is strict by design; adjust to your domain later.
    missing = []
    for term in terms:
        if term in src and term not in hyp:
            missing.append(term)
    return {
        "missing_terms": missing,
        "ok": len(missing) == 0,
    }


def translate_all(tokenizer, model, src_texts, device, batch_size: int = 8, max_len: int = 256):
    hyps = []
    for i in tqdm(range(0, len(src_texts), batch_size), desc="Generating"):
        batch = src_texts[i:i + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len
        ).to(device)

        with torch.no_grad():
            out = model.generate(**inputs, max_length=max_len)

        hyps.extend(tokenizer.batch_decode(out, skip_special_tokens=True))
    return hyps


def try_comet_score(srcs, hyps, refs, device):
    # Optional COMET. If it's not installed, we skip.
    try:
        from comet import download_model, load_from_checkpoint
    except Exception as e:
        return None, f"COMET not available (install `unbabel-comet`). Error: {e}"

    try:
        ckpt = download_model("Unbabel/wmt22-comet-da")
        comet = load_from_checkpoint(ckpt)

        data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(srcs, hyps, refs)]
        gpus = 1 if (device == "cuda") else 0
        out = comet.predict(data, batch_size=8 if gpus else 2, gpus=gpus)
        return float(out["system_score"]), None
    except Exception as e:
        return None, f"COMET failed: {e}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", choices=list(PAIR_TO_LANGS.keys()), required=True,
                   help="Language direction, e.g. en-fr")
    p.add_argument("--model_dir", required=True,
                   help="Path to your fine-tuned model directory (saved by Trainer)")
    p.add_argument("--baseline_model", default=None,
                   help="Optional: also evaluate a baseline model name/path for comparison")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--terms_file", default=None,
                   help="Optional: file with one terminology term per line")
    p.add_argument("--do_comet", action="store_true",
                   help="Optional: compute COMET (requires `unbabel-comet`)")

    args = p.parse_args()

    src_lang, tgt_lang, opus_config = PAIR_TO_LANGS[args.pair]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load OPUS-100 test set
    ds = load_dataset("Helsinki-NLP/opus-100", opus_config, split="test")
    srcs = [ex["translation"][src_lang].strip() for ex in ds]
    refs = [ex["translation"][tgt_lang].strip() for ex in ds]

    terms = load_terms(args.terms_file)

    def eval_one(model_path_or_name: str):
        tokenizer = AutoTokenizer.from_pretrained(model_path_or_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path_or_name).to(device).eval()

        hyps = translate_all(
            tokenizer, model, srcs, device,
            batch_size=args.batch_size if device == "cuda" else max(1, args.batch_size // 2),
            max_len=args.max_len
        )

        bleu = corpus_bleu(hyps, [refs]).score
        chrf = corpus_chrf(hyps, [refs]).score

        # Consistency checks
        num_ok = 0
        term_ok = 0
        samples = []

        for s, r, h in zip(srcs, refs, hyps):
            num_check = check_numbers_preserved(s, h)
            term_check = check_terms_preserved(s, h, terms) if terms else {"ok": True, "missing_terms": []}

            num_ok += int(num_check["ok"])
            term_ok += int(term_check["ok"])

            samples.append({
                "src": s,
                "ref": r,
                "hyp": h,
                "numbers": num_check,
                "terms": term_check,
            })

        metrics = {
            "BLEU": bleu,
            "chrF": chrf,
            "num_samples": len(refs),
            "numbers_ok_rate": num_ok / max(1, len(refs)),
            "terms_ok_rate": term_ok / max(1, len(refs)) if terms else None,
        }

        comet_score = None
        comet_note = None
        if args.do_comet:
            comet_score, comet_note = try_comet_score(srcs, hyps, refs, device)
            metrics["COMET"] = comet_score
            if comet_note:
                metrics["COMET_note"] = comet_note

        return metrics, samples

    results = {}

    # Evaluate fine-tuned model
    ft_metrics, ft_samples = eval_one(args.model_dir)
    results["finetuned"] = ft_metrics

    # Optional baseline evaluation
    base_samples = None
    if args.baseline_model:
        base_metrics, base_samples = eval_one(args.baseline_model)
        results["baseline"] = base_metrics

    os.makedirs("outputs", exist_ok=True)

    out_metrics_path = f"outputs/eval_{args.pair}.json"
    with open(out_metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    out_samples_path = f"outputs/eval_samples_{args.pair}.jsonl"
    with open(out_samples_path, "w", encoding="utf-8") as f:
        # Save only a manageable number of samples for inspection
        # (all samples can be huge; keep first 500 + some failures)
        keep = []
        keep.extend(ft_samples[:500])

        # Add some failures (numbers/terms) to make debugging easy
        for ex in ft_samples:
            if not ex["numbers"]["ok"] or (terms and not ex["terms"]["ok"]):
                keep.append(ex)
            if len(keep) >= 800:
                break

        for ex in keep:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print("Saved:", out_metrics_path)
    print("Saved:", out_samples_path)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()