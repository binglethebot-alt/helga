"""Helga Lab — FastAPI backend (self-hosted, offline)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from helga import __version__
from helga.analysis import bertopic, contexts, ner, preprocess, sentiment, terms, textproc, topics, trends, zeroshot

app = FastAPI(title="Helga Lab")

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# persisted corpus store: {id: {"name", "created", "language", "documents": [...]}}
CORPORA_DIR = Path.home() / ".cache" / "helga" / "lab" / "corpora"
# corpora bundled with the package (seeded into the cache on first run)
BUNDLED_CORPORA_DIR = Path(__file__).parent.parent / "corpora"
_corpora: dict[str, dict] = {}


def _build_documents(corpus_id: str, texts: list[str], filenames: list[str] | None = None) -> list[dict]:
    docs = []
    for i, text in enumerate(texts):
        fn = (filenames[i] if filenames and i < len(filenames) and filenames[i] else f"document-{i+1}.txt")
        docs.append({
            "id": f"{corpus_id}-{i:03d}",
            "filename": fn,
            "source": "",
            "notes": "",
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "chars": len(text),
        })
    return docs


def _default_config(documents: list[dict]) -> dict:
    return {
        "include": [d["id"] for d in documents],
        "order": "storage",
        "segmentation": {"mode": "equal", "n": 10, "size": 500},
    }


def _active_documents(corpus: dict) -> list[dict]:
    docs = corpus.get("documents", [])
    cfg = corpus.get("config", {})
    include = cfg.get("include")
    order = cfg.get("order", "storage")
    if include:
        by_id = {d["id"]: d for d in docs}
        active = [by_id[i] for i in include if i in by_id]
    else:
        active = list(docs)
    if order == "filename":
        active = sorted(active, key=lambda d: d.get("filename", ""))
    return active


def _texts(corpus: dict) -> list[str]:
    if "documents" in corpus:
        return [d["text"] for d in corpus["documents"]]
    return corpus.get("texts", [])


def _migrate_corpus(corpus_id: str, corpus: dict) -> dict:
    if "documents" in corpus:
        if "config" not in corpus:
            corpus["config"] = _default_config(corpus["documents"])
        return corpus
    documents = _build_documents(corpus_id, corpus.get("texts", []))
    return {
        "name": corpus.get("name", "corpus"),
        "created": corpus.get("created", ""),
        "language": corpus.get("language", "en"),
        "documents": documents,
        "config": _default_config(documents),
    }


def _load_corpora() -> None:
    # Seed the cache with any bundled corpora (shipped with the package) so a
    # fresh install already has the example corpora available.
    if BUNDLED_CORPORA_DIR.is_dir():
        for f in BUNDLED_CORPORA_DIR.glob("*.json"):
            dest = CORPORA_DIR / f.name
            if not dest.exists():
                CORPORA_DIR.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(f.read_bytes())
    if not CORPORA_DIR.is_dir():
        return
    for f in CORPORA_DIR.glob("*.json"):
        try:
            corpus = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if "documents" not in corpus:
            corpus = _migrate_corpus(f.stem, corpus)
            _save_corpus(f.stem, corpus)
        _corpora[f.stem] = corpus


def _save_corpus(corpus_id: str, corpus: dict) -> None:
    CORPORA_DIR.mkdir(parents=True, exist_ok=True)
    (CORPORA_DIR / f"{corpus_id}.json").write_text(
        json.dumps(corpus, ensure_ascii=False), encoding="utf-8"
    )


def _corpus_texts(corpus_id: str) -> list[str]:
    return [d["text"] for d in _active_documents(_get_corpus(corpus_id))]


def _corpus_text(corpus_id: str) -> str:
    return "\n\n".join(_corpus_texts(corpus_id))


def _to_csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def _csv_response(csv_text: str, filename: str) -> Response:
    return Response(content=csv_text, media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


class CorpusIn(BaseModel):
    name: str
    texts: list[str]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/corpora")
def create_corpus(corpus: CorpusIn) -> dict:
    corpus_id = str(uuid.uuid4())
    documents = _build_documents(corpus_id, corpus.texts)
    _corpora[corpus_id] = {
        "name": corpus.name,
        "created": datetime.now(timezone.utc).isoformat(),
        "language": "en",
        "documents": documents,
        "config": _default_config(documents),
    }
    _save_corpus(corpus_id, _corpora[corpus_id])
    return {"id": corpus_id, "name": corpus.name, "documents": len(corpus.texts)}


def _extract_text(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        try:
            try:
                import pymupdf as fitz
            except ImportError:  # pymupdf < 1.24
                import fitz

            with fitz.open(stream=data, filetype="pdf") as doc:
                return "\n".join(page.get_text() for page in doc)
        except Exception:
            return ""
    if ext == ".docx":
        try:
            import docx

            d = docx.Document(io.BytesIO(data))
            return "\n".join(p.text for p in d.paragraphs)
        except Exception:
            return ""
    return data.decode("utf-8", errors="replace")


@app.post("/corpora/upload")
async def upload_corpus(
    name: str = Form("Uploaded corpus"),
    files: list[UploadFile] = File(...),
) -> dict:
    texts: list[str] = []
    filenames: list[str] = []
    for f in files:
        data = await f.read()
        text = _extract_text(f.filename or "", data).strip()
        if text:
            texts.append(text)
            filenames.append(f.filename or "")
    if not texts:
        raise HTTPException(status_code=400, detail="No readable text found in the uploaded files")
    corpus_id = str(uuid.uuid4())
    documents = _build_documents(corpus_id, texts, filenames)
    _corpora[corpus_id] = {
        "name": name,
        "created": datetime.now(timezone.utc).isoformat(),
        "language": "en",
        "documents": documents,
        "config": _default_config(documents),
    }
    _save_corpus(corpus_id, _corpora[corpus_id])
    return {"id": corpus_id, "name": name, "documents": len(texts)}


@app.get("/corpora")
def list_corpora() -> list[dict]:
    return [
        {"id": cid, "name": c["name"], "documents": len(_texts(c)),
         "words": len(terms.tokenize("\n\n".join(_texts(c))))}
        for cid, c in _corpora.items()
    ]


@app.delete("/corpora/{corpus_id}")
def delete_corpus(corpus_id: str) -> dict:
    if corpus_id not in _corpora:
        raise HTTPException(status_code=404, detail="corpus not found")
    del _corpora[corpus_id]
    f = CORPORA_DIR / f"{corpus_id}.json"
    if f.exists():
        f.unlink()
    return {"deleted": corpus_id}


def _get_corpus(corpus_id: str) -> dict:
    if corpus_id not in _corpora:
        raise HTTPException(status_code=404, detail="corpus not found")
    return _corpora[corpus_id]


@app.get("/corpora/{corpus_id}/terms")
def read_terms(
    corpus_id: str,
    limit: int = Query(50, ge=1, le=1000),
    stoplist: str = Query("none"),
    custom_stopwords: str = Query(""),
    min_token_length: int = Query(2, ge=1, le=20),
    remove_numbers: bool = Query(False),
    ngram_range: str = Query("1"),
    ranking: str = Query("frequency"),
    format: str = Query("json"),
):
    profile = textproc.Profile(
        stoplist=stoplist,
        custom_stopwords=tuple(w.strip() for w in custom_stopwords.split(",") if w.strip()),
        min_token_length=min_token_length,
        remove_numbers=remove_numbers,
    )
    result = terms.term_analysis(_corpus_texts(corpus_id), profile, limit, ngram_range, ranking)
    if format == "csv":
        return _csv_response(_to_csv(result["terms"]), "terms.csv")
    return result


@app.get("/corpora/{corpus_id}/sentiment")
def read_sentiment(
    corpus_id: str,
    lang: str = Query("en"),
    granularity: str = Query("sentence"),
    lexicon: str = Query("vader"),
    threshold: float = Query(0.05, ge=0.0, le=1.0),
    no_match_policy: str = Query("missing"),
    format: str = Query("json"),
):
    if granularity == "document":
        segs = _corpus_texts(corpus_id)
    else:
        segs = sentiment.split_segments(_corpus_text(corpus_id), granularity)
    result = sentiment.sentiment_arc(segs, lang, lexicon, threshold, no_match_policy)
    if format == "csv":
        rows = [{"position": p, "score": ("" if s is None else s), "cumulative": c,
                 "label": lbl, "coverage": ("" if cov is None else cov)}
                for p, s, c, lbl, cov in zip(result["positions"], result["scores"],
                                             result["cumulative"], result["labels"], result["coverage"])]
        return _csv_response(_to_csv(rows), "sentiment.csv")
    return result


@app.get("/corpora/{corpus_id}/topics")
def read_topics(
    corpus_id: str,
    method: str = Query("lda"),
    n_topics: int = Query(8, ge=1, le=100),
    n_words: int = Query(15, ge=1, le=50),
    lang: str = Query("en"),
    seed: int = Query(42),
    strip_entities: bool = Query(True),
    lemmatize: bool = Query(True),
    compute_coherence: bool = Query(True),
    passes: int = Query(10, ge=1, le=200),
    iterations: int = Query(200, ge=1, le=1000),
    alpha: str = Query("symmetric"),
    eta: str = Query("symmetric"),
    no_below: int = Query(5, ge=1, le=100),
    no_above: float = Query(0.5, ge=0.0, le=1.0),
    embedding_model: str = Query("all-MiniLM-L6-v2"),
    min_topic_size: int = Query(5, ge=1, le=200),
    nr_topics: int = Query(0, ge=0, le=100),
    format: str = Query("json"),
):
    corpus = _get_corpus(corpus_id)
    texts = _corpus_texts(corpus_id)

    if method == "bertopic":
        result = bertopic.topics_bertopic(
            texts, embedding_model=embedding_model, min_topic_size=min_topic_size,
            nr_topics=nr_topics, n_words=n_words, lang=lang, seed=seed,
        )
        result["profile"] = _profile_id(
            method="bertopic", embedding_model=embedding_model,
            min_topic_size=min_topic_size, nr_topics=nr_topics,
            n_words=n_words, lang=lang, seed=seed,
        )
    else:
        result = topics.topics(
            texts, n_topics=n_topics, n_words=n_words, lang=lang, seed=seed,
            passes=passes, iterations=iterations, alpha=alpha, eta=eta,
            no_below=no_below, no_above=no_above,
            strip_entities=strip_entities, lemmatize=lemmatize,
            compute_coherence=compute_coherence,
        )
        result["profile"] = _profile_id(
            lang=lang, strip_entities=strip_entities, lemmatize=lemmatize,
            no_below=no_below, no_above=no_above,
        )

    _docs = _active_documents(corpus)
    for _dt in result.get("doc_topics", []):
        _i = _dt.get("document", -1)
        _dt["document_name"] = _docs[_i]["filename"] if 0 <= _i < len(_docs) else f"doc {_i}"
    result["doc_network"] = topics.doc_network(
        result.get("doc_topics", []), result.get("num_topics", n_topics),
        [dt.get("document_name", "") for dt in result.get("doc_topics", [])],
    )
    if format != "csv":  # the "Run" action (not the CSV export) manages label staleness
        sig = _topic_signature(corpus, method=method, n_topics=n_topics, seed=seed, lang=lang,
                               strip_entities=strip_entities, lemmatize=lemmatize,
                               no_below=no_below, no_above=no_above,
                               embedding_model=embedding_model, min_topic_size=min_topic_size,
                               nr_topics=nr_topics)
        if corpus.get("topic_names_sig") and corpus["topic_names_sig"] != sig:
            corpus["topic_names"] = {}  # topic config changed → old labels are stale
        corpus["topic_names_sig"] = sig
        _save_corpus(corpus_id, corpus)
    topic_names = corpus.get("topic_names", {})
    result["topic_names"] = topic_names
    if format != "csv":
        corpus["topic_overlay"] = {
            "method": method,
            "topics": [
                {"topic": t["topic"], "name": topic_names.get(str(t["topic"]), ""), "words": t["words"][:6]}
                for t in result.get("topics", [])
            ],
            "assignments": {
                _docs[dt["document"]]["id"]: (dt["topics"][0]["topic"] if dt["topics"] else -1)
                for dt in result.get("doc_topics", [])
                if 0 <= dt["document"] < len(_docs)
            },
        }
        _save_corpus(corpus_id, corpus)
    if format == "csv":
        rows = [{"topic": t["topic"], "name": topic_names.get(str(t["topic"]), ""),
                 "words": ", ".join(t["words"])} for t in result.get("topics", [])]
        return _csv_response(_to_csv(rows), "topics.csv")
    return result


class TopicNamePatch(BaseModel):
    name: str


@app.patch("/corpora/{corpus_id}/topic-names/{index}")
def set_topic_name(corpus_id: str, index: int, body: TopicNamePatch) -> dict:
    corpus = _get_corpus(corpus_id)
    names = corpus.setdefault("topic_names", {})
    name = body.name.strip()
    if name:
        names[str(index)] = name
    else:
        names.pop(str(index), None)
    _save_corpus(corpus_id, corpus)
    return {"index": index, "name": name}


@app.get("/corpora/{corpus_id}/contexts")
def read_contexts(
    corpus_id: str,
    query: str = Query(..., min_length=1),
    window: int = Query(6, ge=1, le=20),
    limit: int = Query(50, ge=1, le=500),
    query_mode: str = Query("literal"),
    case_sensitive: bool = Query(False),
    hit_selection: str = Query("first"),
    random_seed: int = Query(42),
    sort_by: str = Query("corpus_order"),
    format: str = Query("json"),
):
    docs = _active_documents(_get_corpus(corpus_id))
    result = contexts.contexts(
        [d["text"] for d in docs], query, window, limit,
        query_mode=query_mode, case_sensitive=case_sensitive,
        hit_selection=hit_selection, random_seed=random_seed,
        sort_by=sort_by, labels=[d["filename"] for d in docs],
    )
    if format == "csv":
        return _csv_response(_to_csv(result["contexts"]), "contexts.csv")
    return result


@app.get("/corpora/{corpus_id}/trends")
def read_trends(
    corpus_id: str,
    query: str = Query(..., min_length=1),
    segments: int = Query(10, ge=2, le=100),
    normalization: str = Query("per_10k"),
    format: str = Query("json"),
):
    corpus = _get_corpus(corpus_id)
    seg = corpus.get("config", {}).get("segmentation", {})
    mode = seg.get("mode", "equal")
    if mode == "documents":
        docs = _active_documents(corpus)
        result = trends.trends_by_document([d["text"] for d in docs], query,
                                           labels=[d["filename"] for d in docs], normalization=normalization)
    elif mode == "chunks":
        size = seg.get("size") or 500
        result = trends.trends_by_chunks(_corpus_text(corpus_id), query, size, normalization=normalization)
    else:
        n = seg.get("n") or segments
        result = trends.trends(_corpus_text(corpus_id), query, n, normalization=normalization)
    if format == "csv":
        rows = [{"segment": m["label"], "position": p, "raw_count": m["raw_count"],
                 "segment_tokens": m["tokens"], "frequency": m["value"]}
                for m, p in zip(result["manifest"], result["positions"])]
        return _csv_response(_to_csv(rows), "trends.csv")
    return result


@app.get("/corpora/{corpus_id}/ner")
def read_ner(
    corpus_id: str,
    lang: str = Query("en"),
    size: str = Query("sm"),
    entity_types: str = Query(""),
    count_unit: str = Query("mentions"),
    aggregation: str = Query("corpus"),
    format: str = Query("json"),
):
    types = [t.strip().upper() for t in entity_types.split(",") if t.strip()] or None
    docs = _active_documents(_get_corpus(corpus_id))
    result = ner.entities([d["text"] for d in docs], lang, size, types, count_unit, aggregation,
                          labels=[d["filename"] for d in docs])
    if format == "csv":
        rows = []
        if aggregation == "document":
            for g in result["documents"]:
                for e in g["entities"]:
                    for ent in e["entities"]:
                        rows.append({"document": g["document"], "label": e["name"],
                                     "text": ent["text"], "count": ent["count"]})
        else:
            for e in result["entities"]:
                for ent in e["entities"]:
                    rows.append({"label": e["name"], "text": ent["text"], "count": ent["count"]})
        return _csv_response(_to_csv(rows), "ner.csv")
    return result


@app.get("/corpora/{corpus_id}/zeroshot")
def read_zeroshot(
    corpus_id: str,
    lang: str = Query("en"),
    labels: str = Query(""),
    template: str = Query(""),
    granularity: str = Query("document"),
    format: str = Query("json"),
):
    label_list = [l.strip() for l in labels.split(",") if l.strip()]
    if not label_list:
        raise HTTPException(status_code=400, detail="Provide at least one candidate label (comma-separated).")
    tmpl = template.strip() or zeroshot._DEFAULT_TEMPLATES.get(lang, zeroshot._DEFAULT_TEMPLATES["en"])
    if granularity == "document":
        segs = _corpus_texts(corpus_id)
    else:
        segs = zeroshot.split_segments(_corpus_text(corpus_id), granularity)
    result = zeroshot.zeroshot_classify(segs, label_list, tmpl, lang)
    if format == "csv":
        rows = []
        for ps in result["per_segment"]:
            row = {"position": ps["position"], "top": ps["top"], "score": ps["score"]}
            row.update(ps["scores"])
            rows.append(row)
        return _csv_response(_to_csv(rows), "zeroshot.csv")
    return result


@app.get("/corpora/{corpus_id}/preprocess")
def read_preprocess(
    corpus_id: str,
    language: str = Query("en"),
    lowercase: bool = Query(True),
    min_token_length: int = Query(2, ge=1, le=20),
    remove_numbers: bool = Query(False),
    stoplist: str = Query("none"),
    custom_stopwords: str = Query(""),
    format: str = Query("json"),
):
    profile = textproc.Profile(
        language=language,
        lowercase=lowercase,
        min_token_length=min_token_length,
        remove_numbers=remove_numbers,
        stoplist=stoplist,
        custom_stopwords=tuple(w.strip() for w in custom_stopwords.split(",") if w.strip()),
    )
    result = preprocess.preprocess(_corpus_text(corpus_id), profile)
    if format == "csv":
        return _csv_response(_to_csv(result["top"]), "preprocess.csv")
    return result


def _profile_id(**settings) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _topic_signature(corpus: dict, **settings) -> str:
    """Fingerprint the active documents + LDA settings that determine topic identity."""
    h = hashlib.sha256()
    for d in _active_documents(corpus):
        h.update((d.get("sha256") or d.get("text", "")).encode())
        h.update(b"\x00")
    h.update(json.dumps(settings, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


@app.get("/environment")
def read_environment() -> dict:
    import platform
    import sys
    from importlib import metadata

    packages = {}
    for dist in ["spacy", "gensim", "scikit-learn", "nltk", "numpy", "fastapi", "uvicorn", "torch", "transformers"]:
        try:
            packages[dist] = metadata.version(dist)
        except Exception:
            packages[dist] = None
    models = {}
    for name in ["en_core_web_sm", "en_core_web_md", "sv_core_news_sm", "sv_core_news_md"]:
        try:
            models[name] = metadata.version(name.replace("_", "-"))
        except Exception:
            models[name] = None
    return {
        "helga_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
        "spacy_models": models,
    }


@app.get("/corpora/{corpus_id}/manifest")
def read_manifest(corpus_id: str) -> dict:
    corpus = _get_corpus(corpus_id)
    docs = [
        {"id": d["id"], "filename": d["filename"], "source": d.get("source", ""),
         "chars": d["chars"], "words": len(terms.tokenize(d["text"])), "sha256": d["sha256"]}
        for d in corpus["documents"]
    ]
    return {
        "name": corpus["name"],
        "created": corpus.get("created", ""),
        "language": corpus.get("language", "en"),
        "documents": len(docs),
        "total_chars": sum(d["chars"] for d in docs),
        "total_words": sum(d["words"] for d in docs),
        "document_details": docs,
    }


@app.get("/corpora/{corpus_id}/documents")
def list_documents(corpus_id: str) -> dict:
    corpus = _get_corpus(corpus_id)
    docs = [
        {"id": d["id"], "filename": d["filename"], "source": d.get("source", ""),
         "notes": d.get("notes", ""), "chars": d["chars"],
         "words": len(terms.tokenize(d["text"])), "sha256": d["sha256"]}
        for d in corpus["documents"]
    ]
    return {"name": corpus["name"], "language": corpus.get("language", "en"), "documents": docs}


@app.get("/corpora/{corpus_id}/documents/{doc_id}")
def read_document(corpus_id: str, doc_id: str) -> dict:
    corpus = _get_corpus(corpus_id)
    for d in corpus["documents"]:
        if d["id"] == doc_id:
            return {**d, "words": len(terms.tokenize(d["text"]))}
    raise HTTPException(status_code=404, detail="document not found")


class DocPatch(BaseModel):
    filename: str | None = None
    source: str | None = None
    notes: str | None = None


@app.patch("/corpora/{corpus_id}/documents/{doc_id}")
def update_document(corpus_id: str, doc_id: str, patch: DocPatch) -> dict:
    corpus = _get_corpus(corpus_id)
    for d in corpus["documents"]:
        if d["id"] == doc_id:
            if patch.filename is not None:
                d["filename"] = patch.filename
            if patch.source is not None:
                d["source"] = patch.source
            if patch.notes is not None:
                d["notes"] = patch.notes
            _save_corpus(corpus_id, corpus)
            return {"updated": doc_id}
    raise HTTPException(status_code=404, detail="document not found")


class ConfigPatch(BaseModel):
    include: list[str] | None = None
    order: str | None = None
    segmentation: dict | None = None


@app.get("/corpora/{corpus_id}/config")
def read_config(corpus_id: str) -> dict:
    corpus = _get_corpus(corpus_id)
    cfg = corpus.get("config", {})
    return {
        "include": cfg.get("include", [d["id"] for d in corpus["documents"]]),
        "order": cfg.get("order", "storage"),
        "segmentation": cfg.get("segmentation", {"mode": "equal", "n": 10}),
    }


@app.patch("/corpora/{corpus_id}/config")
def update_config(corpus_id: str, patch: ConfigPatch) -> dict:
    corpus = _get_corpus(corpus_id)
    cfg = corpus.setdefault("config", {})
    if patch.include is not None:
        cfg["include"] = patch.include
    if patch.order is not None:
        cfg["order"] = patch.order
    if patch.segmentation is not None:
        cfg["segmentation"] = patch.segmentation
    _save_corpus(corpus_id, corpus)
    return {"updated": corpus_id, "config": cfg}


# --- Manual annotation (Taguette-inspired) ---

class TagCreate(BaseModel):
    name: str
    color: str = "#e74c3c"


class TagPatch(BaseModel):
    name: str | None = None
    color: str | None = None


class HighlightCreate(BaseModel):
    doc_id: str
    start: int
    end: int
    tag_ids: list[str] = []
    note: str = ""


def _annotations(corpus: dict) -> dict:
    return corpus.setdefault("annotations", {"tags": [], "highlights": []})


def _doc_lookup(corpus: dict) -> dict:
    return {d["id"]: d for d in corpus["documents"]}


@app.get("/corpora/{corpus_id}/annotations")
def read_annotations(corpus_id: str) -> dict:
    corpus = _get_corpus(corpus_id)
    ann = _annotations(corpus)
    tags_by_id = {t["id"]: t for t in ann["tags"]}
    docs = _doc_lookup(corpus)
    highlights = []
    for h in ann["highlights"]:
        highlights.append({
            **h,
            "document": docs.get(h["doc_id"], {}).get("filename", h["doc_id"]),
            "tags": [tags_by_id.get(tid, {"id": tid, "name": "?", "color": "#999999"}) for tid in h.get("tag_ids", [])],
        })
    return {"tags": ann["tags"], "highlights": highlights, "topic_overlay": corpus.get("topic_overlay", {})}


@app.post("/corpora/{corpus_id}/annotations/tags")
def create_tag(corpus_id: str, body: TagCreate) -> dict:
    corpus = _get_corpus(corpus_id)
    ann = _annotations(corpus)
    tag = {"id": uuid.uuid4().hex[:8], "name": body.name.strip(), "color": body.color}
    ann["tags"].append(tag)
    _save_corpus(corpus_id, corpus)
    return tag


@app.patch("/corpora/{corpus_id}/annotations/tags/{tag_id}")
def update_tag(corpus_id: str, tag_id: str, body: TagPatch) -> dict:
    corpus = _get_corpus(corpus_id)
    ann = _annotations(corpus)
    for t in ann["tags"]:
        if t["id"] == tag_id:
            if body.name is not None:
                t["name"] = body.name.strip()
            if body.color is not None:
                t["color"] = body.color
            _save_corpus(corpus_id, corpus)
            return t
    raise HTTPException(status_code=404, detail="tag not found")


@app.delete("/corpora/{corpus_id}/annotations/tags/{tag_id}")
def delete_tag(corpus_id: str, tag_id: str) -> dict:
    corpus = _get_corpus(corpus_id)
    ann = _annotations(corpus)
    ann["tags"] = [t for t in ann["tags"] if t["id"] != tag_id]
    for h in ann["highlights"]:
        h["tag_ids"] = [tid for tid in h.get("tag_ids", []) if tid != tag_id]
    _save_corpus(corpus_id, corpus)
    return {"deleted": tag_id}


@app.post("/corpora/{corpus_id}/annotations/highlights")
def create_highlight(corpus_id: str, body: HighlightCreate) -> dict:
    corpus = _get_corpus(corpus_id)
    ann = _annotations(corpus)
    doc = _doc_lookup(corpus).get(body.doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="document not found")
    start = max(0, min(body.start, len(doc["text"])))
    end = max(start, min(body.end, len(doc["text"])))
    quote = doc["text"][start:end].strip()
    if not quote:
        raise HTTPException(status_code=400, detail="empty selection")
    hl = {
        "id": uuid.uuid4().hex[:8],
        "doc_id": body.doc_id,
        "start": start,
        "end": end,
        "quote": quote,
        "tag_ids": body.tag_ids,
        "note": body.note.strip(),
        "created": datetime.now(timezone.utc).isoformat(),
    }
    ann["highlights"].append(hl)
    _save_corpus(corpus_id, corpus)
    return hl


@app.delete("/corpora/{corpus_id}/annotations/highlights/{hl_id}")
def delete_highlight(corpus_id: str, hl_id: str) -> dict:
    corpus = _get_corpus(corpus_id)
    ann = _annotations(corpus)
    ann["highlights"] = [h for h in ann["highlights"] if h["id"] != hl_id]
    _save_corpus(corpus_id, corpus)
    return {"deleted": hl_id}


@app.get("/corpora/{corpus_id}/annotations/export")
def export_annotations(corpus_id: str, format: str = Query("csv")):
    corpus = _get_corpus(corpus_id)
    ann = _annotations(corpus)
    tags_by_id = {t["id"]: t for t in ann["tags"]}
    docs = _doc_lookup(corpus)
    if format == "json":
        return read_annotations(corpus_id)
    rows = []
    for h in ann["highlights"]:
        doc_name = docs.get(h["doc_id"], {}).get("filename", h["doc_id"])
        tag_ids = h.get("tag_ids", []) or [None]
        for tid in tag_ids:
            tag_name = tags_by_id.get(tid, {}).get("name", "(untagged)") if tid else "(untagged)"
            rows.append({"document": doc_name, "tag": tag_name, "quote": h["quote"],
                         "start": h["start"], "end": h["end"], "note": h.get("note", "")})
    return _csv_response(_to_csv(rows), "annotations.csv")


class ImportRequest(BaseModel):
    source: str  # "ner" | "sentiment"
    lang: str = "en"
    size: str = "sm"
    entity_types: str = ""  # NER: comma-separated, blank = all
    lexicon: str = "vader"  # sentiment
    granularity: str = "sentence"
    threshold: float = 0.05
    no_match_policy: str = "missing"


_NER_COLORS = {
    "PERSON": "#1565c0", "ORG": "#6a1b9a", "GPE": "#00838f", "LOC": "#00acc1",
    "DATE": "#ef6c00", "TIME": "#e65100", "FAC": "#5d4037", "NORP": "#ad1457",
    "PRODUCT": "#283593", "EVENT": "#f9a825", "WORK_OF_ART": "#455a64", "LAW": "#37474f",
    "MONEY": "#827717", "PERCENT": "#9e9d24", "QUANTITY": "#546e7a", "ORDINAL": "#546e7a", "CARDINAL": "#546e7a",
}
# Sentiment keeps a fixed, semantically-meaningful palette (green=positive, red=negative,
# blue-grey=neutral). NER colours above deliberately avoid these three so the two
# imports never collide.
_SENTIMENT_COLORS = {"positive": "#2e7d32", "negative": "#c62828", "neutral": "#78909c"}
# Fallback pool for the "no two tags share a colour" rule (distinct from the reserved
# sentiment family — no greens, pure reds, or greys).
_TAG_PALETTE = [
    "#d81b60", "#8e24aa", "#5e35b1", "#3949ab", "#1e88e5", "#039be5",
    "#00acc1", "#00838f", "#f9a825", "#ffb300", "#fb8c00", "#ef6c00",
    "#e65100", "#6d4c41", "#5d4037", "#455a64", "#37474f", "#283593",
    "#6a1b9a", "#ad1457",
]
_TOPIC_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                 "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def _find_or_create_tag(corpus: dict, name: str, color: str) -> dict:
    ann = _annotations(corpus)
    for t in ann["tags"]:
        if t["name"].lower() == name.lower():
            return t
    # Rule: no two tags share a colour. If the requested colour is already used by a
    # different tag, fall back to the next unused colour from the palette.
    used = {t["color"].lower() for t in ann["tags"]}
    if color.lower() in used:
        for c in _TAG_PALETTE:
            if c.lower() not in used:
                color = c
                break
    tag = {"id": uuid.uuid4().hex[:8], "name": name, "color": color}
    ann["tags"].append(tag)
    return tag


@app.post("/corpora/{corpus_id}/annotations/import")
def import_annotations(corpus_id: str, body: ImportRequest) -> dict:
    corpus = _get_corpus(corpus_id)
    ann = _annotations(corpus)
    docs = corpus["documents"]
    tags_before = len(ann["tags"])
    n_highlights = 0
    existing = {(h["doc_id"], h["start"], h["end"]) for h in ann["highlights"]}

    if body.source == "ner":
        types = [t.strip().upper() for t in body.entity_types.split(",") if t.strip()] or None
        per_doc = ner.mentions([d["text"] for d in docs], body.lang, body.size, types)
        for d, doc_mentions in zip(docs, per_doc):
            for m in doc_mentions:
                key = (d["id"], m["start"], m["end"])
                if key in existing:
                    continue
                existing.add(key)
                name = ner._LABELS.get(m["label"], m["label"])
                tag = _find_or_create_tag(corpus, name, _NER_COLORS.get(m["label"], "#7f8c8d"))
                ann["highlights"].append({
                    "id": uuid.uuid4().hex[:8], "doc_id": d["id"],
                    "start": m["start"], "end": m["end"], "quote": m["text"],
                    "tag_ids": [tag["id"]], "note": m["label"],
                    "created": datetime.now(timezone.utc).isoformat(),
                })
                n_highlights += 1
    elif body.source == "sentiment":
        for d in docs:
            spans = sentiment.segment_spans(d["text"], body.granularity)
            segs = [s for _, _, s in spans]
            labels = sentiment.label_segments(segs, body.lang, body.lexicon, body.threshold, body.no_match_policy)
            for (start, end, seg), label in zip(spans, labels):
                if label in ("missing", "skip", "neutral"):
                    continue
                key = (d["id"], start, end)
                if key in existing:
                    continue
                existing.add(key)
                tag = _find_or_create_tag(corpus, label, _SENTIMENT_COLORS.get(label, "#95a5a6"))
                ann["highlights"].append({
                    "id": uuid.uuid4().hex[:8], "doc_id": d["id"],
                    "start": start, "end": end, "quote": seg,
                    "tag_ids": [tag["id"]], "note": "sentiment:" + label,
                    "created": datetime.now(timezone.utc).isoformat(),
                })
                n_highlights += 1
    elif body.source == "topics":
        overlay = corpus.get("topic_overlay") or {}
        for t in overlay.get("topics", []):
            name = t.get("name") or f"Topic {t['topic'] + 1}"
            color = _TOPIC_COLORS[t["topic"] % len(_TOPIC_COLORS)]
            _find_or_create_tag(corpus, name, color)
    else:
        raise HTTPException(status_code=400, detail="source must be 'ner', 'sentiment' or 'topics'")

    _save_corpus(corpus_id, corpus)
    return {"highlights": n_highlights, "tags": len(ann["tags"]) - tags_before}


_load_corpora()
