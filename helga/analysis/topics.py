"""LDA topic modelling (gensim) with fiction-aware preprocessing.

For fiction/literary corpora, proper nouns (character names, places) are stripped via
spaCy NER before LDA — otherwise they dominate the topic distributions as "name topics".
See the `topic-modeling` skill (references/fiction-lda-recipe.md) for the rationale.
"""
from __future__ import annotations

import gc
import hashlib
import pickle
import re
from pathlib import Path

_NER_REMOVE = {"PERSON", "GPE", "LOC", "ORG", "PRODUCT", "WORK_OF_ART", "EVENT", "FAC"}
# honorifics + reporting verbs that leak through NER and aren't thematic
_CUSTOM_STOP = {"mr", "mrs", "ms", "dr", "said", "mme", "mme."}
_MODELS = {"en": "en_core_web_sm", "sv": "sv_core_news_sm"}
_nlp: dict[str, object] = {}
_stopwords_cache: dict[str, set[str]] = {}


def _is_number(s: str) -> bool:
    return bool(re.fullmatch(r"\d+", s))


def _load_nlp(lang: str):
    model = _MODELS.get(lang, _MODELS["en"])
    if model not in _nlp:
        import spacy

        nlp = spacy.load(model, disable=["parser"])  # parser is slow; NER + lemmatizer stay
        nlp.max_length = 3_000_000  # allow long documents (novels)
        _nlp[model] = nlp
    return _nlp[model]


def _load_stopwords(lang: str) -> set[str]:
    if lang not in _stopwords_cache:
        import nltk
        from nltk.corpus import stopwords

        name = "english" if lang == "en" else "swedish"
        try:
            _stopwords_cache[lang] = set(stopwords.words(name))
        except (LookupError, OSError):
            nltk.download("stopwords", quiet=True)
            _stopwords_cache[lang] = set(stopwords.words(name))
    return _stopwords_cache[lang]


def _preprocess(texts: list[str], lang: str, strip_entities: bool, lemmatize: bool) -> list[list[str]]:
    nlp = _load_nlp(lang)
    stop = _load_stopwords(lang)
    out: list[list[str]] = []
    for text in texts:
        doc = nlp(text)
        tokens: list[str] = []
        for tok in doc:
            if tok.is_punct or tok.is_space:
                continue
            if strip_entities and tok.ent_type_ in _NER_REMOVE:
                continue
            w = tok.lemma_.lower().strip() if lemmatize else tok.text.lower().strip()
            if len(w) < 3 or w in stop or w in _CUSTOM_STOP or _is_number(w):
                continue
            tokens.append(w)
        out.append(tokens)
        # Free the spaCy Doc (which holds cyclic refs + NER tensors) before the
        # next document, so peak memory is ~one doc instead of the whole corpus.
        del doc
        gc.collect()
    return out


_CACHE_DIR = Path.home() / ".cache" / "helga" / "lab" / "lda-preprocess"
_CACHE_VERSION = "v1"


def _cache_key(texts: list[str], lang: str, strip_entities: bool, lemmatize: bool) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    h.update(f"{_CACHE_VERSION}|{lang}|{strip_entities}|{lemmatize}".encode())
    return h.hexdigest()


def _load_cache(key: str):
    f = _CACHE_DIR / f"{key}.pkl"
    if f.exists():
        try:
            return pickle.loads(f.read_bytes())
        except Exception:
            return None
    return None


def _save_cache(key: str, processed: list[list[str]]) -> None:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (_CACHE_DIR / f"{key}.pkl").write_bytes(pickle.dumps(processed))


def _preprocess_cached(texts: list[str], lang: str, strip_entities: bool, lemmatize: bool) -> list[list[str]]:
    """spaCy NER-strip + lemmatize, memoized on disk by corpus content + params."""
    key = _cache_key(texts, lang, strip_entities, lemmatize)
    cached = _load_cache(key)
    if cached is not None:
        return cached
    processed = _preprocess(texts, lang, strip_entities, lemmatize)
    _save_cache(key, processed)
    return processed


def topics(
    texts: list[str],
    n_topics: int = 8,
    n_words: int = 15,
    lang: str = "en",
    seed: int = 42,
    passes: int = 10,
    iterations: int = 200,
    alpha: str = "symmetric",
    eta: str = "symmetric",
    no_below: int = 5,
    no_above: float = 0.5,
    strip_entities: bool = True,
    lemmatize: bool = True,
    compute_coherence: bool = True,
) -> dict:
    from gensim import corpora
    from gensim.models import CoherenceModel, LdaModel

    docs = []
    orig_idx = []
    for i, t in enumerate(texts):
        if t.strip():
            docs.append(t)
            orig_idx.append(i)
    if len(docs) < 3:
        return {"error": "Need at least 3 documents for LDA", "topics": [], "doc_topics": []}

    processed = _preprocess_cached(docs, lang, strip_entities, lemmatize)
    kept = []
    kept_idx = []
    for j, toks in enumerate(processed):
        if toks:
            kept.append(toks)
            kept_idx.append(orig_idx[j])
    processed = kept
    if len(processed) < 3:
        return {"error": "Too few documents after preprocessing", "topics": [], "doc_topics": []}

    dictionary = corpora.Dictionary(processed)
    nb = max(1, min(no_below, max(1, len(processed) // 2)))
    dictionary.filter_extremes(no_below=nb, no_above=no_above)
    dictionary.compactify()
    if len(dictionary) < 3:  # too few terms after filtering (tiny/homogeneous corpus) — relax
        dictionary = corpora.Dictionary(processed)
        dictionary.compactify()
    corpus = [dictionary.doc2bow(t) for t in processed]
    if not any(corpus):
        return {"error": "No terms after preprocessing", "topics": [], "doc_topics": []}

    n_topics = max(1, min(n_topics, len(dictionary)))

    lda = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=n_topics,
        random_state=seed,
        passes=passes,
        iterations=iterations,
        alpha=alpha,
        eta=eta,
    )

    topics_out = []
    for tid, topic in lda.show_topics(num_topics=n_topics, num_words=n_words, formatted=False):
        topics_out.append({
            "topic": tid,
            "words": [w for w, _ in topic],
            "weights": [round(float(wt), 6) for _, wt in topic],
        })

    doc_topics = [
        {"document": kept_idx[i], "topics": [
            {"topic": t, "weight": round(float(w), 6)}
            for t, w in lda.get_document_topics(c, minimum_probability=0.01)
        ]}
        for i, c in enumerate(corpus)
    ]

    coherence = None
    if compute_coherence:
        try:
            cm = CoherenceModel(model=lda, texts=processed, dictionary=dictionary,
                                coherence="c_v", processes=1)
            coherence = round(float(cm.get_coherence()), 4)
        except Exception:
            coherence = None

    return {
        "model": "gensim-lda",
        "num_topics": n_topics,
        "seed": seed,
        "passes": passes,
        "iterations": iterations,
        "alpha": alpha,
        "eta": eta,
        "no_below": no_below,
        "no_above": no_above,
        "strip_entities": strip_entities,
        "lemmatize": lemmatize,
        "documents": len(processed),
        "vocabulary_size": len(dictionary),
        "coherence": coherence,
        "topics": topics_out,
        "doc_topics": doc_topics,
    }


def doc_network(
    doc_topics: list[dict],
    n_topics: int,
    doc_names: list[str],
    similarity_threshold: float = 0.3,
    max_edges: int = 8,
) -> dict:
    """Build a document similarity network from per-document topic weights.

    Nodes are documents, laid out by PCA of the topic-weight matrix (so documents with
    similar topic distributions cluster). Edges connect documents whose topic
    distributions are cosine-similar above ``similarity_threshold``.
    """
    import numpy as np

    n = len(doc_topics)
    if n == 0:
        return {"nodes": [], "edges": []}
    W = np.zeros((n, n_topics))
    for i, dt in enumerate(doc_topics):
        for t in dt.get("topics", []):
            if 0 <= t["topic"] < n_topics:
                W[i, t["topic"]] = t["weight"]

    dominant = [int(W[i].argmax()) if W[i].sum() > 0 else -1 for i in range(n)]

    norms = np.linalg.norm(W, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    S = (W / norms) @ (W / norms).T  # cosine similarity
    edges = []
    for i in range(n):
        cand = [(float(S[i, j]), j) for j in range(n) if j != i and S[i, j] >= similarity_threshold]
        cand.sort(reverse=True)
        for s, j in cand[:max_edges]:
            if i < j:
                edges.append({"source": i, "target": j, "weight": round(s, 4)})

    # 2D PCA layout (deterministic + reproducible)
    if n >= 2 and n_topics >= 2:
        Wc = W - W.mean(axis=0)
        try:
            u, s, _ = np.linalg.svd(Wc, full_matrices=False)
            xy = u[:, :2] * s[:2]
        except Exception:
            xy = np.zeros((n, 2))
    else:
        xy = np.zeros((n, 2))
    scale = float(np.max(np.abs(xy))) if xy.size else 1.0
    if scale > 0:
        xy = xy / scale

    nodes = [
        {"id": i, "label": doc_names[i] if i < len(doc_names) else f"doc {i}",
         "topic": dominant[i], "x": round(float(xy[i, 0]), 5), "y": round(float(xy[i, 1]), 5)}
        for i in range(n)
    ]
    return {"nodes": nodes, "edges": edges}
