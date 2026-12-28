"""BERTopic topic modelling (sentence-transformers + UMAP + HDBSCAN + c-TF-IDF).

Complement to gensim LDA (``topics.py``). BERTopic recovers finer/synonymous themes from
sentence embeddings; each document is assigned to a single topic (or -1 for outliers),
so document-topic weights are one-hot rather than a distribution.
"""
from __future__ import annotations

_DEFAULT_EMBEDDING = "all-MiniLM-L6-v2"
_EMBED_CACHE: dict[str, object] = {}


def _stopwords_for(lang: str) -> str | list[str]:
    if lang == "sv":
        import nltk
        from nltk.corpus import stopwords as nltk_stop
        try:
            return list(nltk_stop.words("swedish"))
        except (LookupError, OSError):
            nltk.download("stopwords", quiet=True)
            return list(nltk_stop.words("swedish"))
    return "english"


def topics_bertopic(
    texts: list[str],
    embedding_model: str = _DEFAULT_EMBEDDING,
    min_topic_size: int = 5,
    nr_topics: int = 0,  # 0 = auto (no reduction)
    n_words: int = 15,
    lang: str = "en",
    seed: int = 42,
    compute_hierarchy: bool = True,
) -> dict:
    """Run BERTopic and return the same shape as ``topics.topics`` (reindexed, contiguous)."""
    try:
        from bertopic import BERTopic
        from hdbscan import HDBSCAN
        from sentence_transformers import SentenceTransformer
        from sklearn.feature_extraction.text import CountVectorizer
        from umap import UMAP
    except ImportError:
        return {"error": "BERTopic needs the optional 'ml' extra — install with: pip install 'helga[ml]'",
                "topics": [], "doc_topics": []}

    docs: list[str] = []
    orig_idx: list[int] = []
    for i, t in enumerate(texts):
        if t.strip():
            docs.append(t)
            orig_idx.append(i)
    if len(docs) < 3:
        return {"error": "Need at least 3 documents for BERTopic", "topics": [], "doc_topics": []}

    if embedding_model not in _EMBED_CACHE:
        _EMBED_CACHE[embedding_model] = SentenceTransformer(embedding_model)
    embedder = _EMBED_CACHE[embedding_model]

    mts = max(2, min(int(min_topic_size), len(docs)))
    umap_model = UMAP(n_neighbors=min(15, len(docs) - 1), n_components=5,
                      metric="cosine", random_state=seed)
    hdbscan_model = HDBSCAN(min_cluster_size=mts, min_samples=1, prediction_data=True)
    vectorizer_model = CountVectorizer(ngram_range=(1, 2), stop_words=_stopwords_for(lang))

    model = BERTopic(
        embedding_model=embedder,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        min_topic_size=mts,
        nr_topics=int(nr_topics) if nr_topics and nr_topics > 0 else None,
        calculate_probabilities=False,
        verbose=False,
    )
    topic_ids, _ = model.fit_transform(docs)

    # reindex BERTopic's sparse topic ids to contiguous 0..K-1
    real_ids = sorted({int(t) for t in topic_ids if t != -1})
    id_map = {real: i for i, real in enumerate(real_ids)}

    topics_out = []
    for real in real_ids:
        ww = (model.get_topic(real) or [])[:n_words]
        topics_out.append({
            "topic": id_map[real],
            "words": [w for w, _ in ww],
            "weights": [round(float(s), 6) for _, s in ww],
        })

    doc_topics = []
    for i, t in enumerate(topic_ids):
        t = int(t)
        doc_topics.append({
            "document": orig_idx[i],
            "topics": [{"topic": id_map[t], "weight": 1.0}] if t in id_map else [],
        })

    hierarchy = None
    if compute_hierarchy and len(real_ids) >= 2:
        try:
            fig = model.visualize_hierarchy(top_n_topics=min(len(real_ids), 20))
        except Exception:
            try:
                model.hierarchical_topics(docs)
                fig = model.visualize_hierarchy(top_n_topics=min(len(real_ids), 20))
            except Exception:
                fig = None
        if fig is not None:
            try:
                hierarchy = fig.to_json()
            except Exception:
                hierarchy = None

    return {
        "model": "bertopic",
        "embedding_model": embedding_model,
        "num_topics": len(topics_out),
        "min_topic_size": mts,
        "nr_topics": int(nr_topics) if nr_topics else 0,
        "seed": seed,
        "documents": len(docs),
        "topics": topics_out,
        "doc_topics": doc_topics,
        "hierarchy": hierarchy,
    }
