# mt_utils.py
import json
import os
from collections import Counter

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def save_jsonl(path: str, rows):
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def compute_stats(rows):
    n = len(rows)
    pairs = Counter((r["src_lang"], r["tgt_lang"]) for r in rows)

    src_lens = [len(r["src"]) for r in rows] if n else []
    tgt_lens = [len(r["tgt"]) for r in rows] if n else []

    def summary(lengths):
        if not lengths:
            return {"min": 0, "p50": 0, "p90": 0, "max": 0, "mean": 0}
        lengths_sorted = sorted(lengths)
        def pct(p):
            idx = int(round((p/100) * (len(lengths_sorted)-1)))
            return lengths_sorted[idx]
        return {
            "min": lengths_sorted[0],
            "p50": pct(50),
            "p90": pct(90),
            "max": lengths_sorted[-1],
            "mean": sum(lengths)/len(lengths),
        }

    return {
        "num_rows": n,
        "pairs": {f"{a}->{b}": c for (a, b), c in pairs.items()},
        "src_len_chars": summary(src_lens),
        "tgt_len_chars": summary(tgt_lens),
    }