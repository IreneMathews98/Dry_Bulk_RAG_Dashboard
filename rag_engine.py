"""Core retrieval + RAG logic for the dry bulk shipping dashboard.

Ported from retrieving_article.ipynb's validated pipeline: hybrid BM25 +
dense retrieval with Reciprocal Rank Fusion and cross-encoder reranking for
article-level sources, plus chunk-level retrieval + a local Ollama LLM for
the grounded answer. All models/data load lazily and once (module-level
singletons), so the first request after startup is slow (loading models /
building indexes) and every request after that is fast.
"""
import hashlib
import json
import random
import re
import string
import threading
import time
from difflib import SequenceMatcher, get_close_matches
from pathlib import Path

import faiss
import numpy as np
import ollama
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from rag_system_prompt import (ARTICLE_SYSTEM_PROMPT, ARTICLE_USER_REMINDER, RAG_REFUSAL_PHRASE,
                               RAG_SYSTEM_PROMPT, RAG_USER_REMINDER)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = BASE_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

OLLAMA_MODEL = "qwen3:4b-instruct"  # non-thinking variant; plain qwen3:4b thinks and is ~15x slower here

# Questions about "recent"/"lately"/"latest"/... are answered only from articles
# published in the latest calendar month that has data: today's month, or the
# month of the newest article if the scrape is behind. If that month has fewer
# than RECENT_MIN_ARTICLES articles or RECENT_MIN_MARKET_ARTICLES market reports,
# the window is widened back one month at a time and the page says so. A
# question that names a year other than the current one is not restricted.
RECENT_MIN_ARTICLES = 20
RECENT_MIN_MARKET_ARTICLES = 30
# An article counts as a market report if it mentions a Baltic index, FFAs or
# rate/earnings levels. Vessel class names alone don't count: sale and
# newbuilding news mentions them all the time.
MARKET_PATTERN = re.compile(
    r"\b(?:BDI|Baltic Dry|BCI|BPI|BSI|BHSI|C5TC|P[45]TC|S1[01]TC|HS7TC|FFAs?|forward freight|"
    r"(?:spot|freight|charter|timecharter|capesize|cape|panamax|kamsarmax|supramax|ultramax|handysize)"
    r" (?:rates?|earnings|market))\b|\$[\d,.]+k? ?(?:/|per |a )day",
    re.IGNORECASE,
)
# A recent question about the market itself searches only market reports, so
# company news that happens to say "dry bulk market" doesn't crowd them out.
MARKET_QUESTION_PATTERN = re.compile(r"\b(?:markets?|rates?|earnings|index|indices|freight)\b", re.IGNORECASE)
RECENCY_PATTERN = re.compile(
    r"\b(recent(ly)?|lately|latest|newest|current(ly)?|nowadays|these days|right now|"
    r"at the moment|at present|presently|this (week|month)|"
    r"(past|last) (few |couple of )?(days|weeks?|month))\b",
    re.IGNORECASE,
)
YEAR_PATTERN = re.compile(r"\b(19|20)\d{2}\b")
OTHER_YEAR_PATTERN = re.compile(r"\b(last|previous|past) years?\b|\byears? ago\b", re.IGNORECASE)


def is_recency_query(query: str, today: pd.Timestamp | None = None) -> bool:
    if not RECENCY_PATTERN.search(query):
        return False
    year = (today or pd.Timestamp.today()).year
    asks_other_year = any(int(m.group()) != year for m in YEAR_PATTERN.finditer(query))
    return not (asks_other_year or OTHER_YEAR_PATTERN.search(query))


def strip_recency_words(query: str) -> str:
    """Drop "current", "lately", ... before searching; the date window already handles them."""
    stripped = re.sub(r"\s+", " ", RECENCY_PATTERN.sub(" ", query)).strip()
    return stripped if tokenize(stripped) else query

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "for", "to",
    "of", "in", "on", "at", "by", "with", "from", "as", "is", "are", "was",
    "were", "be", "been", "being", "it", "its", "this", "that", "these",
    "those", "i", "you", "he", "she", "we", "they", "them", "his", "her",
    "their", "our", "your", "not", "no", "so", "than", "too", "very", "can",
    "will", "would", "could", "should", "has", "have", "had", "do", "does",
    "did", "about", "into", "up", "down", "out", "over", "under", "again",
    "further", "all", "any", "both", "each", "few", "more", "most", "other",
    "how", "what", "whats", "which", "who", "why", "when", "where",
    "some", "such", "only", "own", "same",
}


# ---------------------------------------------------------------------------
# Data loading & cleaning (identical logic to the notebook, so the chunk
# order here matches the cached embeddings copied from that project).
# ---------------------------------------------------------------------------
def load_sources(data_dir: Path) -> pd.DataFrame:
    hellenic = pd.read_csv(data_dir / "Hellenic_df_full_with_articles.csv")
    splash = pd.read_csv(data_dir / "splash_df_full_with_articles.csv")

    breakwave = pd.read_csv(data_dir / "extracted_articles_new.csv")
    breakwave = breakwave.rename(columns={"Link": "link", "Title": "title", "Content": "text"})
    breakwave["source"] = "Breakwave"
    breakwave["author"] = None
    breakwave["date"] = breakwave["Date"]
    breakwave = breakwave[["source", "title", "date", "author", "link", "text"]]

    common_cols = ["source", "title", "date", "author", "link", "text"]
    return pd.concat(
        [hellenic[common_cols], splash[common_cols], breakwave[common_cols]],
        ignore_index=True,
    )


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    format_by_source = {
        "Hellenic": {"dayfirst": True},
        "Breakwave": {"dayfirst": False},
        "splash": {"dayfirst": False},
    }
    for source, kwargs in format_by_source.items():
        mask = df["source"] == source
        parsed.loc[mask] = pd.to_datetime(df.loc[mask, "date"], errors="coerce", **kwargs)
    df["parsed_date"] = parsed
    return df


def normalize_title(title: str) -> str:
    title = str(title).lower().strip()
    title = title.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", title)


def dedupe_articles(df: pd.DataFrame, title_sim_threshold: float = 0.92) -> pd.DataFrame:
    df = df.drop_duplicates(subset="link", keep="first")

    df["_norm_title"] = df["title"].map(normalize_title)
    df["_block_key"] = df["_norm_title"].str.split().str[:6].str.join(" ")

    keep_mask = np.ones(len(df), dtype=bool)
    df = df.reset_index(drop=True)

    for _, idxs in df.groupby("_block_key").groups.items():
        idxs = list(idxs)
        if len(idxs) < 2:
            continue
        for i in range(len(idxs)):
            if not keep_mask[idxs[i]]:
                continue
            for j in range(i + 1, len(idxs)):
                if not keep_mask[idxs[j]]:
                    continue
                ratio = SequenceMatcher(
                    None, df.loc[idxs[i], "_norm_title"], df.loc[idxs[j], "_norm_title"]
                ).ratio()
                if ratio >= title_sim_threshold:
                    keep_mask[idxs[j]] = False

    return df[keep_mask].drop(columns=["_norm_title", "_block_key"]).reset_index(drop=True)


def flag_short_text(df: pd.DataFrame, min_chars: int = 50) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].fillna("")
    text_len = df["text"].str.len()
    return df[text_len >= min_chars].reset_index(drop=True)


def build_articles() -> pd.DataFrame:
    articles_raw = load_sources(DATA_DIR)
    articles_raw = parse_dates(articles_raw)
    articles_raw = dedupe_articles(articles_raw)
    articles = flag_short_text(articles_raw, min_chars=50)
    articles = articles.rename(columns={"parsed_date": "date_parsed"})
    articles["article_id"] = articles.index
    articles["search_text"] = articles["title"].fillna("") + ". " + articles["text"].fillna("")
    articles["is_market"] = articles["search_text"].str.contains(MARKET_PATTERN)
    return articles


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunk_words = words[start:start + chunk_size]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        if start + chunk_size >= len(words):
            break
    return chunks


def build_chunks(df: pd.DataFrame, text_field: str) -> pd.DataFrame:
    records = []
    for article_id, text in zip(df["article_id"], df[text_field]):
        for chunk in chunk_text(text):
            records.append({"article_id": article_id, "chunk_text": chunk})
    chunks_df = pd.DataFrame(records)
    chunks_df["chunk_id"] = chunks_df.index
    return chunks_df


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS]


def build_bm25_index(tokenized: list[list[str]]) -> BM25Okapi:
    return BM25Okapi(tokenized)


# ---------------------------------------------------------------------------
# Spelling correction against the articles' own vocabulary
# ---------------------------------------------------------------------------
# BM25 and the "recent"/"market" question detection need exact words, so
# misspelled query words are replaced by the closest word the articles use
# often ("capesise" -> "capesize", "recetly" -> "recently"). The dense search
# and the LLM cope with typos on their own; they get the corrected query too.
SPELL_KNOWN_COUNT = 3     # a word in at least this many chunks is taken as correctly spelled
SPELL_MIN_COUNT = 20      # a replacement must appear in at least this many chunks
SPELL_CUTOFF = 0.8        # difflib similarity needed to accept a replacement


def build_vocab(tokenized: list[list[str]]) -> dict[str, int]:
    """Number of chunks each word appears in."""
    counts: dict[str, int] = {}
    for tokens in tokenized:
        for w in set(tokens):
            counts[w] = counts.get(w, 0) + 1
    return counts


def build_spell_index(vocab: dict[str, int]) -> dict[str, list[str]]:
    """Common alphabetic words grouped by first letter (typos rarely hit the first letter)."""
    index: dict[str, list[str]] = {}
    for w, n in vocab.items():
        if n >= SPELL_MIN_COUNT and w.isalpha() and len(w) >= 3:
            index.setdefault(w[0], []).append(w)
    return index


def correct_spelling(query: str, vocab: dict[str, int],
                     index: dict[str, list[str]]) -> tuple[str, list[tuple[str, str]]]:
    """Return the corrected query and the (original, replacement) pairs."""
    corrections = []

    def fix(match: re.Match) -> str:
        word = match.group()
        low = word.lower()
        if len(low) < 4 or low in STOPWORDS or vocab.get(low, 0) >= SPELL_KNOWN_COUNT:
            return word
        candidates = [w for w in index.get(low[0], ()) if abs(len(w) - len(low)) <= 2]
        matches = get_close_matches(low, candidates, n=5, cutoff=SPELL_CUTOFF)
        if not matches:
            return word
        # Among (nearly) equally close words, take the most common: "markt" -> "market", not "markit".
        ratios = {w: SequenceMatcher(None, low, w).ratio() for w in matches}
        top = max(ratios.values())
        best = max((w for w in matches if ratios[w] >= top - 0.02), key=lambda w: vocab[w])
        best = best.capitalize() if word[0].isupper() else best
        corrections.append((word, best))
        return best

    return re.sub(r"[A-Za-z]+", fix, query), corrections


def bm25_search_chunks(bm25: BM25Okapi, chunks_df: pd.DataFrame, query: str) -> np.ndarray:
    return bm25.get_scores(tokenize(query))


def bm25_search_chunks_topk(bm25: BM25Okapi, chunks_df: pd.DataFrame, query: str, top_k: int = 100,
                            allowed_mask: np.ndarray | None = None):
    scores = bm25_search_chunks(bm25, chunks_df, query)
    chunk_ids = chunks_df["chunk_id"].values
    order = np.argsort(-scores)
    if allowed_mask is not None:
        order = order[allowed_mask[order]]
    order = order[:top_k]
    return [(int(chunk_ids[i]), float(scores[i])) for i in order]


def bm25_search_articles_topk(bm25: BM25Okapi, chunks_df: pd.DataFrame, query: str, top_k: int = 200,
                              allowed_mask: np.ndarray | None = None):
    scores = bm25_search_chunks(bm25, chunks_df, query)
    tmp = pd.DataFrame({"article_id": chunks_df["article_id"], "score": scores})
    if allowed_mask is not None:
        tmp = tmp[allowed_mask]
    article_scores = tmp.groupby("article_id")["score"].max()
    top = article_scores.sort_values(ascending=False).head(top_k)
    return list(top.items())


# ---------------------------------------------------------------------------
# Dense retrieval (bge-small-en-v1.5 + FAISS)
# ---------------------------------------------------------------------------
_embed_model = None


def get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model


def embed_texts(texts: list[str], is_query: bool = False, batch_size: int = 64) -> np.ndarray:
    model = get_embed_model()
    if is_query:
        texts = [BGE_QUERY_PREFIX + t for t in texts]
    embeddings = model.encode(
        texts, batch_size=batch_size, show_progress_bar=False,
        normalize_embeddings=True, convert_to_numpy=True,
    )
    return embeddings.astype("float32")


def chunk_fingerprints(texts) -> np.ndarray:
    """A 64-bit fingerprint of each chunk's text: the same text always gets the same number."""
    return np.fromiter(
        (int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest(), "little") for t in texts),
        dtype=np.uint64, count=len(texts),
    )


def build_or_load_dense_index(chunks_df: pd.DataFrame, cache_prefix: str, force_rebuild: bool = False,
                              progress=None):
    """Load the FAISS index from cache/, embedding only chunks whose text isn't cached yet.

    Next to the embeddings, cache/ keeps a fingerprint of each chunk's text. After a scrape,
    every chunk whose text was embedded before reuses its saved vector, wherever it now sits
    in the table, and only new or changed chunks go through the embedding model. The index is
    rebuilt from the reused + new vectors, which takes seconds.

    `progress(done, total)` is called while new chunks are embedded (used for the app's status line).
    """
    emb_path = CACHE_DIR / f"{cache_prefix}_embeddings.npy"
    index_path = CACHE_DIR / f"{cache_prefix}_faiss.index"
    fp_path = CACHE_DIR / f"{cache_prefix}_fingerprints.npy"
    meta_path = CACHE_DIR / f"{cache_prefix}_embeddings.json"

    texts = chunks_df["chunk_text"].tolist()
    fingerprints = chunk_fingerprints(texts)

    old_emb = old_fp = None
    if not force_rebuild and emb_path.exists() and index_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        if meta.get("model", EMBED_MODEL_NAME) != EMBED_MODEL_NAME:
            print(f"Embedding model changed ({meta['model']} -> {EMBED_MODEL_NAME}): embedding all chunks again.")
        elif fp_path.exists():
            old_fp = np.load(fp_path)
            if np.array_equal(old_fp, fingerprints):
                return faiss.read_index(str(index_path))          # nothing changed
            old_emb = np.load(emb_path, mmap_mode="r")
            if len(old_emb) != len(old_fp):                      # inconsistent cache: start over
                print("Cached embeddings and fingerprints don't match: embedding all chunks again.")
                old_emb = old_fp = None
        else:
            # Cache from before fingerprints were stored: trust it if the chunk count matches
            # (the previous behaviour) and record fingerprints so the next change is incremental.
            index = faiss.read_index(str(index_path))
            if index.ntotal == len(chunks_df):
                np.save(fp_path, fingerprints)
                meta_path.write_text(json.dumps({"model": EMBED_MODEL_NAME, "chunks": len(texts)}),
                                     encoding="utf-8")
                return index
            print(f"Cached index has {index.ntotal:,} vectors but the data has {len(chunks_df):,} chunks, "
                  f"and it predates chunk fingerprints: embedding all chunks once.")

    # Which rows can reuse a cached vector?
    position_of = {}
    if old_fp is not None:
        for pos, fp in enumerate(old_fp.tolist()):
            position_of.setdefault(fp, pos)
    reuse = np.array([position_of.get(fp, -1) for fp in fingerprints.tolist()], dtype=np.int64)
    new_rows = np.flatnonzero(reuse < 0)

    dim = get_embed_model().get_sentence_embedding_dimension()
    embeddings = np.empty((len(texts), dim), dtype="float32")
    if len(new_rows) < len(texts):
        kept = np.flatnonzero(reuse >= 0)
        embeddings[kept] = old_emb[reuse[kept]]
    print(f"Dense index: reusing {len(texts) - len(new_rows):,} cached embeddings, "
          f"embedding {len(new_rows):,} new chunks.")

    # Embed new chunks in blocks so progress can be reported (the model batches inside each block).
    block = 1024
    started = time.perf_counter()
    for i in range(0, len(new_rows), block):
        rows = new_rows[i:i + block]
        embeddings[rows] = embed_texts([texts[r] for r in rows], is_query=False)
        done = min(i + block, len(new_rows))
        rate = done / max(time.perf_counter() - started, 1e-6)
        print(f"  embedded {done:,}/{len(new_rows):,} chunks  (~{(len(new_rows) - done) / rate / 60:.0f} min left)",
              flush=True)
        if progress:
            progress(done, len(new_rows))
    del old_emb  # release the memory-mapped file before overwriting it (Windows locks open files)

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    # Write to temporary names first, so an interrupted run never leaves a half-written cache.
    tmp_emb, tmp_index, tmp_fp = (p.with_name(p.stem + ".tmp" + p.suffix) for p in (emb_path, index_path, fp_path))
    np.save(tmp_emb, embeddings)
    faiss.write_index(index, str(tmp_index))
    np.save(tmp_fp, fingerprints)
    for tmp, final in ((tmp_emb, emb_path), (tmp_index, index_path), (tmp_fp, fp_path)):
        tmp.replace(final)
    meta_path.write_text(json.dumps({"model": EMBED_MODEL_NAME, "chunks": len(texts)}), encoding="utf-8")
    return index


def _faiss_search(index: faiss.Index, query_vec: np.ndarray, k: int, allowed_positions: np.ndarray | None):
    """Search the flat index, optionally restricted to the given row positions.
    Returns (scores, positions) with FAISS's -1 padding dropped."""
    if allowed_positions is None:
        scores, positions = index.search(query_vec, min(k, index.ntotal))
    else:
        selector = faiss.IDSelectorBatch(allowed_positions.astype("int64"))
        params = faiss.SearchParameters(sel=selector)
        scores, positions = index.search(query_vec, min(k, len(allowed_positions)), params=params)
    keep = positions[0] >= 0
    return scores[0][keep], positions[0][keep]


def dense_search_chunks_topk(index: faiss.Index, chunks_df: pd.DataFrame, query: str, top_k: int = 100,
                             allowed_positions: np.ndarray | None = None):
    query_vec = embed_texts([query], is_query=True)
    scores, positions = _faiss_search(index, query_vec, top_k, allowed_positions)
    chunk_ids = chunks_df.iloc[positions]["chunk_id"].values
    return [(int(cid), float(s)) for cid, s in zip(chunk_ids, scores)]


def dense_search_articles_topk(index: faiss.Index, chunks_df: pd.DataFrame, query: str, top_k: int = 200, search_k_chunks: int = 2000,
                               allowed_positions: np.ndarray | None = None):
    query_vec = embed_texts([query], is_query=True)
    scores, positions = _faiss_search(index, query_vec, search_k_chunks, allowed_positions)
    tmp = pd.DataFrame({
        "article_id": chunks_df.iloc[positions]["article_id"].values,
        "score": scores,
    })
    article_scores = tmp.groupby("article_id")["score"].max()
    top = article_scores.sort_values(ascending=False).head(top_k)
    return list(top.items())


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------
def rrf_fuse(ranked_lists: list[list[tuple[int, float]]], k: int = 60, top_k: int = 100):
    rrf_scores: dict[int, float] = {}
    for ranked_list in ranked_lists:
        for rank, (item_id, _score) in enumerate(ranked_list, start=1):
            rrf_scores[item_id] = rrf_scores.get(item_id, 0.0) + 1.0 / (k + rank)
    fused = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)
    return fused[:top_k]


# ---------------------------------------------------------------------------
# Cross-encoder reranking
# ---------------------------------------------------------------------------
_rerank_model = None


def get_rerank_model() -> CrossEncoder:
    global _rerank_model
    if _rerank_model is None:
        _rerank_model = CrossEncoder(RERANK_MODEL_NAME)
    return _rerank_model


def rerank_article_snippet(row: pd.Series, n_words: int = 300) -> str:
    title = str(row["title"])
    body_words = str(row["text"]).split()[:n_words]
    return title + ". " + " ".join(body_words)


def rerank_articles(query: str, candidate_ids: list[int], df: pd.DataFrame) -> list[tuple[int, float]]:
    model = get_rerank_model()
    cand_df = df.set_index("article_id").loc[candidate_ids]
    pairs = [(query, rerank_article_snippet(row)) for _, row in cand_df.iterrows()]
    scores = model.predict(pairs, show_progress_bar=False)
    return sorted(zip(candidate_ids, scores), key=lambda kv: kv[1], reverse=True)


def rerank_chunks(query: str, chunk_ids: list[int], chunks_df: pd.DataFrame) -> list[tuple[int, float]]:
    model = get_rerank_model()
    cand = chunks_df.set_index("chunk_id").loc[chunk_ids]
    pairs = [(query, text) for text in cand["chunk_text"]]
    scores = model.predict(pairs, show_progress_bar=False)
    return sorted(zip(chunk_ids, scores), key=lambda kv: kv[1], reverse=True)


# ---------------------------------------------------------------------------
# Ollama generation
# ---------------------------------------------------------------------------
def ensure_ollama_model(model_name: str) -> None:
    local_models = {m.model for m in ollama.list().models}
    if model_name in local_models or f"{model_name}:latest" in local_models:
        return
    print(f"Pulling Ollama model '{model_name}' (one-time download)...")
    for _ in ollama.pull(model_name, stream=True):
        pass
    print(f"Done pulling '{model_name}'.")


def build_context_block(top_chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(top_chunks, start=1):
        date_str = c["date"].date() if pd.notna(c["date"]) else "unknown date"
        header = f"[{i}] {c['title']} ({c['source']}, {date_str})"
        blocks.append(f"{header}\n{c['chunk_text']}")
    return "\n\n".join(blocks)


class AnswerCancelled(Exception):
    """Raised when the user stops a question while it is being answered."""


def generate_answer(question: str, context_block: str, model: str = OLLAMA_MODEL,
                    recent: dict | None = None, cancel: threading.Event | None = None,
                    system_prompt: str = RAG_SYSTEM_PROMPT, reminder: str = RAG_USER_REMINDER) -> tuple[str, float]:
    note = ""
    if recent is not None:
        note = (f"\n\nNote: this question is about recent developments. 'Recent' means {recent['label']}, "
                f"and all passages above were published in that period. Talk only about that period.")
        if recent["stale"]:
            note += (f" There are no newer articles: the latest is from {recent['latest'].strftime('%d %B %Y')}, "
                     f"so describe the market as of then and say so.")
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Context:\n{context_block}\n\n{reminder}{note}\n\nQuestion: {question}"},
    ]
    t0 = time.perf_counter()
    # Streamed so a stop request can end it between tokens: closing the stream
    # closes the connection, and Ollama stops generating.
    stream = ollama.chat(model=model, messages=messages, stream=True,
                         options={"num_ctx": 8192, "num_predict": 400})  # hard cap on answer length
    parts = []
    try:
        for chunk in stream:
            if cancel is not None and cancel.is_set():
                raise AnswerCancelled()
            parts.append(chunk["message"]["content"])
    finally:
        stream.close()
    latency_ms = (time.perf_counter() - t0) * 1000
    return "".join(parts), latency_ms


# ---------------------------------------------------------------------------
# Single-article view: readable paragraphs, and questions about one article
# ---------------------------------------------------------------------------
ARTICLE_MAX_WORDS = 2000    # longer articles: only the paragraphs most relevant to the question go to the LLM


def split_paragraphs(text: str, min_words: int = 60) -> list[str]:
    """The article text has no line breaks; group its sentences into paragraphs of ~60+ words."""
    text = re.sub(r"(?<=[.!?\"”])\s+Tags(\s+[^\s.!?]+){1,15}\s*$", "", str(text).strip())   # Splash pages end with "Tags <topics>"
    sentences = re.split(r"(?<=[.!?\"”])\s+(?=[A-Z0-9\"“‘(])", text)
    paragraphs, current, words = [], [], 0
    for sentence in sentences:
        current.append(sentence)
        words += len(sentence.split())
        if words >= min_words:
            paragraphs.append(" ".join(current))
            current, words = [], 0
    if current:
        if paragraphs and words < min_words // 3:
            paragraphs[-1] += " " + " ".join(current)   # don't end on a one-line scrap
        else:
            paragraphs.append(" ".join(current))
    return paragraphs


def extract_citations(answer_text: str) -> list[int]:
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer_text)})


# ---------------------------------------------------------------------------
# Engine: lazily built once, shared across requests.
# ---------------------------------------------------------------------------
class Engine:
    def __init__(self):
        self.articles: pd.DataFrame | None = None
        self.chunks: pd.DataFrame | None = None
        self.bm25: BM25Okapi | None = None
        self.faiss_index: faiss.Index | None = None
        self.chunk_dates: np.ndarray | None = None  # publication date of each chunk's article
        self.chunk_is_market: np.ndarray | None = None  # whether each chunk's article is a market report
        self.vocab: dict[str, int] = {}                  # word -> number of chunks it appears in
        self.spell_index: dict[str, list[str]] = {}      # common words by first letter, for corrections
        self.ready = False
        self.status = "not started"
        self._lock = threading.Lock()

    def build(self):
        with self._lock:
            if self.ready:
                return
            self.status = "loading & cleaning articles"
            self.articles = build_articles()

            self.status = "chunking articles"
            self.chunks = build_chunks(self.articles, "search_text")

            self.status = "building BM25 index"
            tokenized = [tokenize(t) for t in self.chunks["chunk_text"]]
            self.bm25 = build_bm25_index(tokenized)
            self.vocab = build_vocab(tokenized)
            self.spell_index = build_spell_index(self.vocab)
            del tokenized

            self.status = "loading dense embeddings (only new chunks are embedded)"

            def embedding_progress(done, total):
                self.status = f"embedding new chunks: {done:,} of {total:,}"

            self.faiss_index = build_or_load_dense_index(self.chunks, cache_prefix="prod",
                                                         progress=embedding_progress)

            by_article = self.articles.set_index("article_id")
            self.chunk_dates = by_article["date_parsed"].reindex(self.chunks["article_id"]).to_numpy()
            self.chunk_is_market = by_article["is_market"].reindex(self.chunks["article_id"]).to_numpy()

            self.status = "warming up cross-encoder"
            get_rerank_model()

            self.status = "checking Ollama model"
            ensure_ollama_model(OLLAMA_MODEL)

            self.ready = True
            self.status = (f"ready ({len(self.articles)} articles, {len(self.chunks)} chunks; "
                           f"'recent' = {self.recent_window()['label']})")

    def build_async(self):
        threading.Thread(target=self.build, daemon=True).start()

    def recent_window(self, today: pd.Timestamp | None = None) -> dict:
        """Latest month with data, widened back a month at a time until it has enough
        articles and enough market reports."""
        today = (today or pd.Timestamp.today()).normalize()
        dates = self.articles["date_parsed"]
        is_market = self.articles["is_market"]
        latest = dates.max().normalize()
        month_start = min(today, latest).replace(day=1)
        end = month_start + pd.offsets.MonthBegin(1)   # exclusive

        def counts(start):
            in_window = (dates >= start) & (dates < end)
            return int(in_window.sum()), int((in_window & is_market).sum())

        start = month_start
        n_articles, n_market = counts(start)
        while ((n_articles < RECENT_MIN_ARTICLES or n_market < RECENT_MIN_MARKET_ARTICLES)
               and start > dates.min()):
            start -= pd.offsets.MonthBegin(1)
            n_articles, n_market = counts(start)

        last_month = month_start.strftime("%B %Y")
        label = last_month if start == month_start else f"{start.strftime('%B %Y')} to {last_month}"
        mask = (self.chunk_dates >= start) & (self.chunk_dates < end)
        return {
            "start": start, "end": end, "label": label,
            "requested": today.strftime("%B %Y"),
            "stale": latest < today.replace(day=1),   # no articles from this month yet
            "latest": latest,
            "fallback": start != month_start,
            "n_articles": n_articles,
            "n_market": n_market,
            "mask": mask,                       # bool per chunk row (BM25)
            "positions": np.flatnonzero(mask),  # FAISS row positions
        }

    def latest_articles(self, n: int = 12, market_only: bool = False, snippet_words: int = 40) -> list[dict]:
        """Newest articles first, for the opening page's news list."""
        df = self.articles[self.articles["is_market"]] if market_only else self.articles
        df = df.sort_values("date_parsed", ascending=False).head(n)
        results = []
        for _, row in df.iterrows():
            words = str(row["text"]).split()
            snippet = " ".join(words[:snippet_words]) + (" ..." if len(words) > snippet_words else "")
            results.append({
                "article_id": int(row["article_id"]),
                "title": row["title"], "link": row["link"], "source": row["source"],
                "date": row["date_parsed"], "snippet": snippet,
            })
        return results

    # -- single article ----------------------------------------------------
    def get_article(self, article_id: int) -> dict | None:
        if article_id not in self.articles.index:
            return None
        row = self.articles.loc[article_id]       # article_id is the row index
        author = row["author"] if isinstance(row["author"], str) and row["author"].strip() else None
        return {
            "article_id": int(article_id),
            "title": row["title"],
            "source": row["source"],
            "author": author,
            "date": row["date_parsed"],
            "link": row["link"],
            "paragraphs": split_paragraphs(row["text"]),
        }

    def related_articles(self, article_id: int, n_days: int = 3, per_day: int = 8,
                         snippet_words: int = 28) -> list[dict]:
        """Articles from the same day and the days before it (the n_days most recent
        days with articles, up to that date), grouped by day; market reports first."""
        date = self.articles.at[article_id, "date_parsed"]
        if pd.isna(date):
            return []
        df = self.articles[(self.articles["date_parsed"] <= date) & (self.articles.index != article_id)]
        days = sorted(df["date_parsed"].dropna().dt.normalize().unique(), reverse=True)[:n_days]
        groups = []
        for day in days:
            on_day = df[df["date_parsed"].dt.normalize() == day].sort_values("is_market", ascending=False).head(per_day)
            items = []
            for aid, row in on_day.iterrows():
                words = str(row["text"]).split()
                snippet = " ".join(words[:snippet_words]) + (" ..." if len(words) > snippet_words else "")
                items.append({"article_id": int(aid), "title": row["title"], "source": row["source"],
                              "snippet": snippet, "is_market": bool(row["is_market"])})
            gap = (date.normalize() - day).days
            label = "Same day" if gap == 0 else "Day before" if gap == 1 else "Earlier"
            groups.append({"date": pd.Timestamp(day), "label": label, "articles": items})
        return groups

    def answer_article(self, article_id: int, question: str, cancel: threading.Event | None = None) -> dict:
        """Answer a question from one article's paragraphs (numbered as on its page)."""
        article = self.get_article(article_id)
        if article is None:
            raise KeyError(f"No article {article_id}")
        numbered = list(enumerate(article["paragraphs"], start=1))
        total_words = sum(len(p.split()) for _, p in numbered)
        if total_words > ARTICLE_MAX_WORDS:
            # Long article: keep the paragraphs the reranker scores highest for this question, in article order.
            scores = get_rerank_model().predict([(question, p) for _, p in numbered], show_progress_bar=False)
            keep, words = set(), 0
            for idx in np.argsort(-scores):
                n, p = numbered[idx]
                if words + len(p.split()) > ARTICLE_MAX_WORDS and keep:
                    continue
                keep.add(n)
                words += len(p.split())
            numbered = [(n, p) for n, p in numbered if n in keep]

        date_str = article["date"].strftime("%d %B %Y") if pd.notna(article["date"]) else "unknown date"
        context_block = (f"Article: {article['title']} ({article['source']}, published {date_str})\n\n"
                         + "\n\n".join(f"[{n}] {p}" for n, p in numbered))
        if cancel is not None and cancel.is_set():
            raise AnswerCancelled()
        answer_text, generation_ms = generate_answer(
            question, context_block, cancel=cancel,
            system_prompt=ARTICLE_SYSTEM_PROMPT, reminder=ARTICLE_USER_REMINDER)
        return {
            "question": question,
            "answer": answer_text,
            "cited": extract_citations(answer_text),
            "n_paragraphs_used": len(numbered),
            "n_paragraphs": len(article["paragraphs"]),
            "generation_ms": generation_ms,
        }

    # -- article-level hybrid search (for the "sources" list) --------------
    def search_articles(self, query: str, top_n: int = 8, bm25_k=200, dense_k=200, fused_k=50,
                        recent: dict | None = None) -> list[dict]:
        r = recent or {"mask": None, "positions": None}
        bm25_hits = bm25_search_articles_topk(self.bm25, self.chunks, query, top_k=bm25_k, allowed_mask=r["mask"])
        dense_hits = dense_search_articles_topk(self.faiss_index, self.chunks, query, top_k=dense_k,
                                                allowed_positions=r["positions"])
        fused = rrf_fuse([bm25_hits, dense_hits], k=60, top_k=fused_k)
        candidate_ids = [aid for aid, _ in fused]
        reranked = rerank_articles(query, candidate_ids, self.articles)[:top_n]

        results = []
        for aid, score in reranked:
            row = self.articles.set_index("article_id").loc[aid]
            results.append({
                "article_id": int(aid),
                "score": float(score),
                "title": row["title"],
                "date": row["date_parsed"],
                "source": row["source"],
                "link": row["link"],
            })
        # The most relevant articles are picked above; show them newest first.
        results.sort(key=lambda s: s["date"] if pd.notna(s["date"]) else pd.Timestamp.min, reverse=True)
        return results

    # -- chunk-level retrieval (for the LLM's grounded context) ------------
    def retrieve_top_chunks(self, query: str, final_k=5, bm25_k=100, dense_k=100, fused_k=30,
                            recent: dict | None = None) -> list[dict]:
        r = recent or {"mask": None, "positions": None}
        bm25_hits = bm25_search_chunks_topk(self.bm25, self.chunks, query, top_k=bm25_k, allowed_mask=r["mask"])
        dense_hits = dense_search_chunks_topk(self.faiss_index, self.chunks, query, top_k=dense_k,
                                              allowed_positions=r["positions"])
        fused = rrf_fuse([bm25_hits, dense_hits], k=60, top_k=fused_k)
        chunk_ids = [cid for cid, _ in fused]
        reranked = rerank_chunks(query, chunk_ids, self.chunks)[:final_k]

        results = []
        for cid, score in reranked:
            chunk_row = self.chunks.set_index("chunk_id").loc[cid]
            article = self.articles.set_index("article_id").loc[chunk_row["article_id"]]
            results.append({
                "chunk_id": int(cid),
                "score": float(score),
                "article_id": int(chunk_row["article_id"]),
                "chunk_text": chunk_row["chunk_text"],
                "title": article["title"],
                "date": article["date_parsed"],
                "source": article["source"],
                "link": article["link"],
            })
        return results

    def answer(self, question: str, n_sources: int = 8, cancel: threading.Event | None = None) -> dict:
        """Answer a question. Setting `cancel` stops it at the next step (raises AnswerCancelled)."""
        def check_cancel():
            if cancel is not None and cancel.is_set():
                raise AnswerCancelled()

        corrected, corrections = correct_spelling(question, self.vocab, self.spell_index)
        recent = self.recent_window() if is_recency_query(corrected) else None
        search_query = strip_recency_words(corrected) if recent else corrected
        if recent and MARKET_QUESTION_PATTERN.search(corrected):
            mask = recent["mask"] & self.chunk_is_market
            recent = {**recent, "mask": mask, "positions": np.flatnonzero(mask), "market_only": True}

        t0 = time.perf_counter()
        check_cancel()
        top_chunks = self.retrieve_top_chunks(search_query, final_k=5, recent=recent)
        check_cancel()
        sources = self.search_articles(search_query, top_n=n_sources, recent=recent)
        retrieval_ms = (time.perf_counter() - t0) * 1000
        check_cancel()

        context_block = build_context_block(top_chunks)
        answer_text, generation_ms = generate_answer(corrected, context_block, recent=recent, cancel=cancel)
        cited = extract_citations(answer_text)

        return {
            "question": question,
            "corrected_question": corrected if corrections else None,
            "corrections": corrections,
            "recent": {k: v for k, v in recent.items() if k not in ("mask", "positions")} if recent else None,
            "answer": answer_text,
            "cited_chunk_numbers": cited,
            "context_chunks": top_chunks,
            "sources": sources,
            "retrieval_ms": retrieval_ms,
            "generation_ms": generation_ms,
        }


engine = Engine()
