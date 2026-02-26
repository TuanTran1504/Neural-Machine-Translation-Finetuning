import xxhash
from datasketch import MinHash, MinHashLSH

def exact_dedupe(rows):
    seen = set()
    out = []
    for r in rows:
        key = (r["src_lang"], r["tgt_lang"], r["src"].strip(), r["tgt"].strip())
        h = xxhash.xxh3_64(str(key)).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append(r)
    return out

def _minhash(text, ngram=5, num_perm=128):
    m = MinHash(num_perm=num_perm)
    t = text.lower()
    grams = {t[i:i+ngram] for i in range(max(1, len(t)-ngram+1))}
    for g in grams:
        m.update(g.encode("utf-8"))
    return m

def near_dedupe_minhash(rows, threshold=0.9):
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    kept = []
    for i, r in enumerate(rows):
        mh = _minhash(r["src"] + " ||| " + r["tgt"])
        hits = lsh.query(mh)
        if hits:
            continue
        lsh.insert(str(i), mh)
        kept.append(r)
    return kept