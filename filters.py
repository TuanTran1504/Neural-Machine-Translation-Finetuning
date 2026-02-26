import re
import regex as ure
import langid

def basic_length_filter(src, tgt, min_chars=3, max_chars=300):
    return (min_chars <= len(src) <= max_chars) and (min_chars <= len(tgt) <= max_chars)

def length_ratio_filter(src, tgt, max_ratio=3.0):
    a, b = len(src), len(tgt)
    if a == 0 or b == 0:
        return False
    r = max(a, b) / min(a, b)
    return r <= max_ratio

def copy_rate_filter(src, tgt, max_copy=0.6):
    # crude but effective: character overlap proxy
    if not src or not tgt:
        return False
    sset = set(src.lower())
    tset = set(tgt.lower())
    overlap = len(sset & tset) / max(1, len(tset))
    return overlap < max_copy or src.lower() != tgt.lower()

import unicodedata

def punct_num_ratio_filter(src, tgt, max_ratio=0.35):
    def is_punct(ch: str) -> bool:
        return unicodedata.category(ch).startswith("P")

    def ratio(x: str) -> float:
        punct_num = sum((ch.isdigit() or is_punct(ch)) for ch in x)
        return punct_num / max(1, len(x))

    return ratio(src) <= max_ratio and ratio(tgt) <= max_ratio

SCRIPT_PATTERNS = {
    "latin": ure.compile(r"\p{Latin}"),
    "cyrillic": ure.compile(r"\p{Cyrillic}"),
    "arabic": ure.compile(r"\p{Arabic}"),
    "han": ure.compile(r"\p{Han}"),
}

LANG_SCRIPT = {
    "en": "latin", "fr": "latin", "de": "latin", "sw": "latin",
}
SCRIPT_PATTERNS.update({
    "hiragana": ure.compile(r"\p{Hiragana}"),
    "katakana": ure.compile(r"\p{Katakana}"),
    "han": ure.compile(r"\p{Han}"),
})

LANG_SCRIPT.update({
    "ja": "han",  
})
def script_filter(src_lang, tgt_lang, src, tgt, min_hits=2):
    ss = LANG_SCRIPT.get(src_lang, None)
    ts = LANG_SCRIPT.get(tgt_lang, None)
    if ss and SCRIPT_PATTERNS[ss].findall(src) and len(SCRIPT_PATTERNS[ss].findall(src)) < min_hits:
        return False
    if ts and SCRIPT_PATTERNS[ts].findall(tgt) and len(SCRIPT_PATTERNS[ts].findall(tgt)) < min_hits:
        return False
    return True

def langid_filter(src_lang, tgt_lang, src, tgt):
    # replacing with fastText/CLD3 in future work.
    sl, _ = langid.classify(src)
    tl, _ = langid.classify(tgt)
    return (sl == src_lang) and (tl == tgt_lang)