import json
import random
from datasets import load_dataset
from tqdm import tqdm

from filters import (
    basic_length_filter, length_ratio_filter, copy_rate_filter,
    script_filter, langid_filter, punct_num_ratio_filter
)
from dedupe import exact_dedupe, near_dedupe_minhash
from mt_utils import compute_stats, save_jsonl


LANG_PAIRS = [
    ("en", "vi"),
    ("en", "ja"),
]

def load_opus100(src, tgt, split="train"):

    ds = load_dataset("Helsinki-NLP/opus-100", f"{src}-{tgt}", split=split)
    return ds

def run_pipeline(split="train", max_per_pair=50000, seed=7):
    random.seed(seed)

    all_rows = []
    for src, tgt in LANG_PAIRS:
        ds = load_opus100(src, tgt, split=split)
        if max_per_pair is not None:
            ds = ds.shuffle(seed=seed).select(range(min(max_per_pair, len(ds))))

        for ex in ds:
            s = ex["translation"][src].strip()
            t = ex["translation"][tgt].strip()
            all_rows.append({"src_lang": src, "tgt_lang": tgt, "src": s, "tgt": t})

    before_stats = compute_stats(all_rows)

    # Filters 
    kept = []
    for r in tqdm(all_rows, desc="Filtering"):
        if not basic_length_filter(r["src"], r["tgt"]): 
            continue
        if not length_ratio_filter(r["src"], r["tgt"], max_ratio=3.0):
            continue
        if not copy_rate_filter(r["src"], r["tgt"], max_copy=0.6):
            continue
        if not punct_num_ratio_filter(r["src"], r["tgt"], max_ratio=0.35):
            continue
        if not script_filter(r["src_lang"], r["tgt_lang"], r["src"], r["tgt"]):
            continue
        if not langid_filter(r["src_lang"], r["tgt_lang"], r["src"], r["tgt"]):
            continue
        kept.append(r)

    # --- Dedup ---
    kept = exact_dedupe(kept)
    kept = near_dedupe_minhash(kept, threshold=0.9)

    after_stats = compute_stats(kept)

    return kept, before_stats, after_stats

if __name__ == "__main__":
    kept, before_stats, after_stats = run_pipeline(split="train", max_per_pair=50000)

    with open("outputs/stats.json", "w", encoding="utf-8") as f:
        json.dump({"before": before_stats, "after": after_stats}, f, indent=2)

    save_jsonl("outputs/clean_train_vi.jsonl", kept)

    sample = random.sample(kept, k=min(50, len(kept)))
    save_jsonl("outputs/samples_after.jsonl", sample)
    print("Done. Saved outputs/stats.json and outputs/clean_train.jsonl")