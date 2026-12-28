"""Zero-shot classification (RoBERTa NLI: English + Swedish KB-Lab)."""
from __future__ import annotations

import re
from collections import Counter

_MODELS = {
    "en": "cross-encoder/nli-roberta-base",
    "sv": "KBLab/megatron-bert-large-swedish-cased-165-zero-shot",
}
_DEFAULT_TEMPLATES = {
    "en": "This text is about {}.",
    "sv": "Detta exempel handlar om {}.",
}
_BATCH = 8

_pipeline: tuple[str, object] | None = None


def split_segments(text: str, granularity: str = "document") -> list[str]:
    """Split text into segments (used for paragraph/sentence granularity)."""
    if granularity == "document":
        return [text] if text.strip() else []
    if granularity == "paragraph":
        return [s.strip() for s in re.split(r"\n\s*\n", text) if s.strip()]
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _get_pipeline(lang: str):
    global _pipeline
    if _pipeline is not None and _pipeline[0] == lang:
        return _pipeline[1]
    # Only one model sits in memory at a time: unload the previous one first.
    if _pipeline is not None:
        _pipeline = None
        import gc

        gc.collect()
    try:
        from transformers import pipeline
    except ImportError:
        raise RuntimeError("Zero-shot classification needs the optional 'ml' extra — install with: pip install 'helga[ml]'")

    _pipeline = (lang, pipeline("zero-shot-classification", model=_MODELS[lang]))
    return _pipeline[1]


def _truncate(text: str, tokenizer, max_len: int) -> str:
    ids = tokenizer.encode(text, truncation=True, max_length=max_len)
    return tokenizer.decode(ids, skip_special_tokens=True)


def classify_segments(segs: list[str], labels: list[str], template: str, lang: str) -> list[dict]:
    classifier = _get_pipeline(lang)
    tokenizer = classifier.tokenizer
    # BERT-family models cap at ~512 tokens; reserve headroom for the
    # hypothesis template + special tokens, then truncate each segment.
    max_len = min(int(getattr(tokenizer, "model_max_length", 512) or 512), 512) - 24
    results: list[dict] = []
    for i in range(0, len(segs), _BATCH):
        chunk = [_truncate(s, tokenizer, max_len) for s in segs[i : i + _BATCH]]
        r = classifier(chunk, candidate_labels=labels, hypothesis_template=template, multi_label=False, truncation=True)
        if not isinstance(r, list):
            r = [r]
        results.extend(r)
    return results


def zeroshot_classify(segs: list[str], labels: list[str], template: str, lang: str) -> dict:
    empty = {
        "segments": 0, "model": _MODELS.get(lang, _MODELS["en"]), "lang": lang,
        "template": template, "labels": labels, "distribution": {}, "distribution_pct": {},
        "mean_confidence": 0.0, "per_segment": [],
    }
    if not segs or not labels:
        return empty

    try:
        results = classify_segments(segs, labels, template, lang)
    except (ImportError, RuntimeError) as e:
        empty["error"] = str(e)
        return empty
    top = [r["labels"][0] for r in results]
    counts = Counter(top)
    n = len(results)

    distribution = {lab: counts.get(lab, 0) for lab in labels}
    distribution_pct = {lab: round(counts.get(lab, 0) / n * 100, 2) for lab in labels}
    per_segment = []
    for i, r in enumerate(results):
        per_segment.append({
            "position": i,
            "top": r["labels"][0],
            "score": round(float(r["scores"][0]), 4),
            "scores": {lab: round(float(s), 4) for lab, s in zip(r["labels"], r["scores"])},
        })
    mean_conf = round(float(sum(r["scores"][0] for r in results) / n), 4)

    return {
        "segments": n,
        "model": _MODELS.get(lang, _MODELS["en"]),
        "lang": lang,
        "template": template,
        "labels": labels,
        "distribution": distribution,
        "distribution_pct": distribution_pct,
        "mean_confidence": mean_conf,
        "per_segment": per_segment,
    }
