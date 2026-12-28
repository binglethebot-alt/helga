"""Named Entity Recognition (spaCy) — entity-type filter, mentions vs unique, aggregation."""
from __future__ import annotations

from collections import Counter, defaultdict

_MODELS = {
    "en": {"sm": "en_core_web_sm", "md": "en_core_web_md"},
    "sv": {"sm": "sv_core_news_sm", "md": "sv_core_news_md"},
}
_LABELS = {
    "PERSON": "Person", "NORP": "Nationality / group", "FAC": "Facility",
    "ORG": "Organization", "GPE": "Place (country / city)", "LOC": "Location",
    "PRODUCT": "Product", "EVENT": "Event", "WORK_OF_ART": "Work of art",
    "LAW": "Law", "DATE": "Date", "TIME": "Time", "MONEY": "Money",
    "PERCENT": "Percent", "QUANTITY": "Quantity", "ORDINAL": "Ordinal",
    "CARDINAL": "Number",
}
_nlp: dict[str, object] = {}


def _load_nlp(model_name: str):
    if model_name not in _nlp:
        import spacy

        try:
            nlp = spacy.load(model_name)
        except OSError:
            import subprocess
            import sys

            subprocess.run([sys.executable, "-m", "spacy", "download", model_name], check=True)
            nlp = spacy.load(model_name)
        nlp.max_length = 3_000_000  # allow long documents (novels)
        _nlp[model_name] = nlp
    return _nlp[model_name]


def _count_doc(doc, entity_types: set[str] | None, count_unit: str) -> dict[str, Counter]:
    by_label: dict[str, Counter] = defaultdict(Counter)
    for ent in doc.ents:
        if entity_types and ent.label_ not in entity_types:
            continue
        text = ent.text.strip()
        if count_unit == "unique":
            by_label[ent.label_][text] = 1
        else:
            by_label[ent.label_][text] += 1
    return by_label


def _format(by_label: dict[str, Counter], count_unit: str) -> list[dict]:
    result = []
    for label in sorted(by_label):
        counter = by_label[label]
        if count_unit == "unique":
            items = sorted(counter.items())
        else:
            items = counter.most_common(50)
        result.append({
            "label": label,
            "name": _LABELS.get(label, label),
            "count": len(counter) if count_unit == "unique" else sum(counter.values()),
            "entities": [{"text": t, "count": c} for t, c in items],
        })
    return result


def entities(
    texts: list[str],
    lang: str = "en",
    size: str = "sm",
    entity_types: list[str] | None = None,
    count_unit: str = "mentions",
    aggregation: str = "corpus",
    labels: list[str] | None = None,
) -> dict:
    model_name = _MODELS.get(lang, _MODELS["en"]).get(size, _MODELS["en"]["sm"])
    nlp = _load_nlp(model_name)
    type_set = {t.upper() for t in entity_types} if entity_types else None

    import importlib.metadata as md

    try:
        resolved_version = md.version(model_name.replace("_", "-"))
    except Exception:
        resolved_version = None

    base = {
        "language": lang,
        "model": model_name,
        "model_version": resolved_version,
        "count_unit": count_unit,
        "aggregation": aggregation,
        "entity_types": entity_types or "all",
    }

    if aggregation == "document":
        documents = []
        for doc_id, text in enumerate(texts):
            by_label = _count_doc(nlp(text), type_set, count_unit)
            documents.append({
                "document": labels[doc_id] if labels else f"doc {doc_id + 1}",
                "entities": _format(by_label, count_unit),
            })
        return {**base, "documents": documents}

    by_label: dict[str, Counter] = defaultdict(Counter)
    for text in texts:
        doc = nlp(text)
        for ent in doc.ents:
            if type_set and ent.label_ not in type_set:
                continue
            text_key = ent.text.strip()
            if count_unit == "unique":
                by_label[ent.label_][text_key] = 1
            else:
                by_label[ent.label_][text_key] += 1

    return {**base, "entities": _format(by_label, count_unit)}


def mentions(texts: list[str], lang: str = "en", size: str = "sm", entity_types: list[str] | None = None) -> list[list[dict]]:
    """Return per-document entity mentions with character offsets + labels."""
    model_name = _MODELS.get(lang, _MODELS["en"]).get(size, _MODELS["en"]["sm"])
    nlp = _load_nlp(model_name)
    type_set = {t.upper() for t in entity_types} if entity_types else None
    out = []
    for text in texts:
        doc = nlp(text)
        out.append([
            {"label": ent.label_, "text": ent.text, "start": ent.start_char, "end": ent.end_char}
            for ent in doc.ents if not type_set or ent.label_ in type_set
        ])
    return out
