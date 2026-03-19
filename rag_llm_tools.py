import argparse
import hashlib
import json
import logging
import math
import os
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import torch
from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from transformers import AutoModel, AutoTokenizer

PROTOCOL_DOC_PATH = "updated_protocol.docx"
RAG_STORE_DIR = "protocol_rag_index_store"
PARA_EMB_CACHE = "paragraph_embs_cache.pkl"
INDEX_FILE = "index.pkl"
INDEX_META_FILE = "index_meta.json"

RAG_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBED_MODEL = os.getenv("HF_EMBED_MODEL", "sentence-transformers/all-mpnet-base-v2")

TOP_K = 4
MIN_SCORE = 0.2
MAX_CHARS = 2000
CHUNK_OVERLAP = 200

logging.basicConfig(level=logging.INFO, format="%(message)s")


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def load_emb_cache(path: str = PARA_EMB_CACHE) -> dict:
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return {}


def save_emb_cache(cache: dict, path: str = PARA_EMB_CACHE):
    with open(path, "wb") as f:
        pickle.dump(cache, f)


EMB_CACHE = load_emb_cache()
_embed_tokenizer = None
_embed_model = None
_embed_device = "cuda" if torch.cuda.is_available() else "cpu"


def _get_api_key() -> Optional[str]:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _gemini_post(endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    api_key = _get_api_key()
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY before calling Gemini.")
    url = f"https://generativelanguage.googleapis.com/v1beta/{endpoint}?key={api_key}"
    response = requests.post(url, json=payload, timeout=120)
    if not response.ok:
        raise RuntimeError(
            f"Gemini API request failed ({response.status_code}) for {endpoint}: {response.text}"
        )
    return response.json()


def _load_local_embedder():
    global _embed_tokenizer, _embed_model
    if _embed_tokenizer is not None and _embed_model is not None:
        return _embed_tokenizer, _embed_model

    _embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    _embed_model = AutoModel.from_pretrained(EMBED_MODEL)
    _embed_model.to(_embed_device)
    _embed_model.eval()
    return _embed_tokenizer, _embed_model


def _mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def _compute_local_embedding(text: str) -> List[float]:
    tokenizer, model = _load_local_embedder()
    encoded = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    encoded = {k: v.to(_embed_device) for k, v in encoded.items()}
    with torch.no_grad():
        output = model(**encoded)
        pooled = _mean_pool(output.last_hidden_state, encoded["attention_mask"])
        normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
    return normalized[0].detach().cpu().numpy().astype(np.float32).tolist()


def get_cached_embedding(text: str):
    key = _hash(text)
    if key in EMB_CACHE:
        return EMB_CACHE[key]

    emb = _compute_local_embedding(text)
    EMB_CACHE[key] = emb
    return emb


class SimpleTextSplitter:
    def __init__(self, chunk_size: int, chunk_overlap: int):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> List[str]:
        text = text.strip()
        if not text:
            return []
        if len(text) <= self.chunk_size:
            return [text]

        chunks: List[str] = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            if end < text_len:
                last_break = max(
                    text.rfind("\n\n", start, end),
                    text.rfind("\n", start, end),
                    text.rfind(". ", start, end),
                    text.rfind(" ", start, end),
                )
                if last_break > start + self.chunk_size // 2:
                    end = last_break + (0 if text[last_break:last_break + 2] == "\n\n" else 1)

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= text_len:
                break
            start = max(end - self.chunk_overlap, start + 1)

        return chunks


splitter = SimpleTextSplitter(chunk_size=MAX_CHARS, chunk_overlap=CHUNK_OVERLAP)


def iter_block_items(parent):
    for child in parent.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            yield Table(child, parent)


def load_with_hierarchy(doc_path: str) -> List["SimpleDocument"]:
    doc = Document(doc_path)
    stack: List[Tuple[int, str, List[str]]] = []
    docs: List[SimpleDocument] = []

    def flush_to(level: int):
        while stack and stack[-1][0] >= level:
            _, title, paras = stack.pop()
            if not paras:
                continue
            content = "\n".join(paras).strip()
            parent_path = " > ".join(item[1] for item in stack)
            path = f"{parent_path} > {title}" if parent_path else title
            for chunk in splitter.split_text(content):
                docs.append(
                    SimpleDocument(
                        text=chunk,
                        metadata={"section": title, "path": path, "source": doc_path},
                    )
                )

    toc_title_re = re.compile(r"^TABLE OF CONTENTS$", re.IGNORECASE)
    toc_entry_re = re.compile(r"^.+\.{3,}\s*\d+\s*$")
    heading_pref = "Heading"
    numeric_re = re.compile(r"^\s*(\d+(?:\.\d+)*)\.\s*(.+)$")
    in_toc = False

    for block in iter_block_items(doc):
        if isinstance(block, Paragraph):
            text = block.text.replace("\u00A0", " ").strip()
            style = block.style.name if block.style else ""
            if not text:
                continue

            if toc_title_re.match(text):
                in_toc = True
                continue
            if in_toc and toc_entry_re.match(text):
                continue
            if in_toc and (style.startswith(heading_pref) or numeric_re.match(text)):
                in_toc = False
            if in_toc:
                continue

            if style.startswith(heading_pref):
                try:
                    lvl = int(style.split()[-1])
                except ValueError:
                    lvl = 1
                flush_to(lvl)
                stack.append((lvl, text, []))
                continue

            m = numeric_re.match(text)
            if m:
                prefix, title = m.groups()
                lvl = prefix.count(".") + 1
                flush_to(lvl)
                stack.append((lvl, title.strip(), []))
                continue

            if text.isupper() and " " in text and len(text) < 80:
                flush_to(1)
                stack.append((1, text.title(), []))
                continue

            if not stack:
                stack.append((0, "Body", []))
            stack[-1][2].append(text)

        elif isinstance(block, Table):
            if not stack:
                stack.append((0, "Body", []))
            rows = []
            for row in block.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    rows.append(" | ".join(cells))
            if rows:
                stack[-1][2].extend(rows)

    flush_to(0)
    return docs


def _resolve_protocol_path() -> str:
    primary = Path(PROTOCOL_DOC_PATH)
    if primary.exists():
        return str(primary)

    candidates = sorted(Path(".").glob("*Zinc*acceptability*.docx"))
    if candidates:
        return str(candidates[0])

    generic = sorted(Path(".").glob("*protocol*.docx"))
    if generic:
        return str(generic[0])

    raise FileNotFoundError(
        f"Protocol DOCX not found. Expected '{PROTOCOL_DOC_PATH}' or a matching '*protocol*.docx' file."
    )


@dataclass
class SimpleDocument:
    text: str
    metadata: Dict[str, Any]

    @property
    def node(self) -> "SimpleDocument":
        return self


@dataclass
class RetrievalResult:
    doc: SimpleDocument
    score: float

    @property
    def text(self) -> str:
        return self.doc.text

    @property
    def metadata(self) -> Dict[str, Any]:
        return self.doc.metadata

    @property
    def node(self) -> SimpleDocument:
        return self.doc


@dataclass
class ResponseWithSources:
    response: str
    source_nodes: List[RetrievalResult]

    def __str__(self) -> str:
        return self.response


class SimpleRetriever:
    def __init__(self, index: "SimpleVectorIndex", similarity_top_k: int = TOP_K, similarity_cutoff: float = MIN_SCORE):
        self.index = index
        self.similarity_top_k = similarity_top_k
        self.similarity_cutoff = similarity_cutoff

    def retrieve(self, query: str) -> List[RetrievalResult]:
        return self.index.search(query, top_k=self.similarity_top_k, cutoff=self.similarity_cutoff)


class SimpleQueryEngine:
    def __init__(self, index: "SimpleVectorIndex", query_template: str = ""):
        self.index = index
        self.query_template = query_template or DEFAULT_QUERY_TEMPLATE

    def query(self, query: str) -> ResponseWithSources:
        docs = self.index.search(query, top_k=TOP_K, cutoff=MIN_SCORE)
        answer = answer_with_context(query, [r.doc for r in docs], query_template=self.query_template)
        return ResponseWithSources(response=answer, source_nodes=docs)


class SimpleVectorIndex:
    def __init__(
        self,
        docs: List[SimpleDocument],
        embeddings: List[Optional[List[float]]],
        tokenized_docs: List[List[str]],
        idf: Dict[str, float],
        avg_doc_len: float,
        protocol_path: str,
    ):
        self.docs = docs
        self.embeddings = embeddings
        self.tokenized_docs = tokenized_docs
        self.idf = idf
        self.avg_doc_len = avg_doc_len
        self.protocol_path = protocol_path
        self.docstore = docs

    def as_retriever(self, similarity_top_k: int = TOP_K, similarity_cutoff: float = MIN_SCORE):
        return SimpleRetriever(self, similarity_top_k=similarity_top_k, similarity_cutoff=similarity_cutoff)

    def as_query_engine(self, response_mode: str = "", query_template: str = "", verbose: bool = False):
        return SimpleQueryEngine(self, query_template=query_template)

    def storage_context(self):
        return self

    def persist(self, persist_dir: str = RAG_STORE_DIR):
        os.makedirs(persist_dir, exist_ok=True)
        payload = {
            "docs": [{"text": d.text, "metadata": d.metadata} for d in self.docs],
            "embeddings": self.embeddings,
            "tokenized_docs": self.tokenized_docs,
            "idf": self.idf,
            "avg_doc_len": self.avg_doc_len,
            "protocol_path": self.protocol_path,
        }
        with open(os.path.join(persist_dir, INDEX_FILE), "wb") as f:
            pickle.dump(payload, f)

    def _bm25_score(self, query_tokens: List[str], doc_idx: int) -> float:
        tokens = self.tokenized_docs[doc_idx]
        if not tokens:
            return 0.0
        tf: Dict[str, int] = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1

        score = 0.0
        k1 = 1.5
        b = 0.75
        doc_len = len(tokens)
        for token in query_tokens:
            if token not in tf:
                continue
            idf = self.idf.get(token, 0.0)
            freq = tf[token]
            denom = freq + k1 * (1 - b + b * doc_len / max(self.avg_doc_len, 1.0))
            score += idf * ((freq * (k1 + 1)) / denom)
        return score

    def search(self, query: str, top_k: int = TOP_K, cutoff: float = MIN_SCORE) -> List[RetrievalResult]:
        query_tokens = _tokenize(query)
        query_embedding = None
        if _get_api_key():
            query_embedding = _get_query_embedding(query)

        scored: List[RetrievalResult] = []
        bm25_scores = [self._bm25_score(query_tokens, i) for i in range(len(self.docs))]
        max_bm25 = max(bm25_scores) if bm25_scores else 0.0

        for idx, doc in enumerate(self.docs):
            bm25_norm = (bm25_scores[idx] / max_bm25) if max_bm25 > 0 else 0.0
            dense_score = 0.0
            doc_embedding = self.embeddings[idx] if idx < len(self.embeddings) else None
            if query_embedding and doc_embedding:
                dense_score = _cosine_similarity(query_embedding, doc_embedding)

            if query_embedding is None:
                final_score = bm25_norm
            else:
                final_score = 0.65 * dense_score + 0.35 * bm25_norm

            if final_score >= cutoff or bm25_norm > 0:
                scored.append(RetrievalResult(doc=doc, score=final_score))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


class SimpleSummaryIndex:
    def __init__(self, vector_index: SimpleVectorIndex):
        self.vector_index = vector_index

    def as_retriever(self, similarity_top_k: int = TOP_K, similarity_cutoff: float = MIN_SCORE):
        return self.vector_index.as_retriever(similarity_top_k=similarity_top_k, similarity_cutoff=similarity_cutoff)

    def as_query_engine(self, response_mode: str = "", query_template: str = "", verbose: bool = False):
        return self.vector_index.as_query_engine(response_mode=response_mode, query_template=query_template, verbose=verbose)


def _get_query_embedding(text: str) -> Optional[List[float]]:
    key = f"query::{_hash(text)}"
    if key in EMB_CACHE:
        return EMB_CACHE[key]

    emb = _compute_local_embedding(text)
    EMB_CACHE[key] = emb
    return emb


def _build_idf(tokenized_docs: List[List[str]]) -> Dict[str, float]:
    total_docs = max(len(tokenized_docs), 1)
    df: Dict[str, int] = {}
    for tokens in tokenized_docs:
        for token in set(tokens):
            df[token] = df.get(token, 0) + 1
    return {token: math.log((total_docs - freq + 0.5) / (freq + 0.5) + 1) for token, freq in df.items()}


def _load_persisted_index() -> Optional[SimpleVectorIndex]:
    index_path = os.path.join(RAG_STORE_DIR, INDEX_FILE)
    if not os.path.exists(index_path):
        return None
    with open(index_path, "rb") as f:
        payload = pickle.load(f)
    docs = [SimpleDocument(**doc) for doc in payload["docs"]]
    return SimpleVectorIndex(
        docs=docs,
        embeddings=payload["embeddings"],
        tokenized_docs=payload["tokenized_docs"],
        idf=payload["idf"],
        avg_doc_len=payload["avg_doc_len"],
        protocol_path=payload["protocol_path"],
    )


_summary_index: Optional[SimpleSummaryIndex] = None
_vector_index: Optional[SimpleVectorIndex] = None


def build_or_load_index() -> SimpleSummaryIndex:
    global _vector_index, _summary_index

    protocol_path = _resolve_protocol_path()
    os.makedirs(RAG_STORE_DIR, exist_ok=True)
    meta_path = os.path.join(RAG_STORE_DIR, INDEX_META_FILE)
    current_sig = {
        "protocol_path": str(Path(protocol_path).resolve()),
        "protocol_mtime": os.path.getmtime(protocol_path),
        "embed_model": EMBED_MODEL,
    }

    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            saved_sig = json.load(f)
        if saved_sig == current_sig:
            persisted = _load_persisted_index()
            if persisted is not None:
                _vector_index = persisted
                _summary_index = SimpleSummaryIndex(persisted)
                logging.info(f"Loaded existing RAG index from {RAG_STORE_DIR}")
                return _summary_index

    docs = load_with_hierarchy(protocol_path)
    tokenized_docs = [_tokenize(doc.text) for doc in docs]
    avg_doc_len = sum(len(tokens) for tokens in tokenized_docs) / max(len(tokenized_docs), 1)
    idf = _build_idf(tokenized_docs)

    embeddings: List[Optional[List[float]]] = []
    try:
        for doc in docs:
            embeddings.append(get_cached_embedding(doc.text))
    except Exception as exc:
        logging.info(f"Local embedding model unavailable ({exc}). Building lexical-only index.")
        embeddings = [None] * len(docs)

    _vector_index = SimpleVectorIndex(
        docs=docs,
        embeddings=embeddings,
        tokenized_docs=tokenized_docs,
        idf=idf,
        avg_doc_len=avg_doc_len,
        protocol_path=protocol_path,
    )
    _summary_index = SimpleSummaryIndex(_vector_index)

    _vector_index.persist(RAG_STORE_DIR)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(current_sig, f, indent=2)
    save_emb_cache(EMB_CACHE)

    logging.info(f"Built hybrid RAG index with {len(docs)} chunks from {protocol_path}")
    return _summary_index


def _get_index() -> SimpleSummaryIndex:
    global _summary_index
    if _summary_index is None:
        build_or_load_index()
    return _summary_index


def _get_vector_index() -> SimpleVectorIndex:
    global _vector_index
    if _vector_index is None:
        build_or_load_index()
    return _vector_index


def retrieve_context(query: str, top_k: int = TOP_K, cutoff: float = MIN_SCORE) -> List[RetrievalResult]:
    summary_idx = _get_index()
    hybrid_ret = summary_idx.as_retriever(similarity_top_k=top_k, similarity_cutoff=cutoff)
    return hybrid_ret.retrieve(query)


DEFAULT_QUERY_TEMPLATE = (
    "If you cannot find the answer in the context, say 'I don't know.'\n\n"
    "Context:\n{context_str}\n\n"
    "Question: {query_str}"
)


def _generate_with_gemini(prompt: str) -> str:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }
    data = _gemini_post(f"models/{RAG_MODEL}:generateContent", payload)
    candidates = data.get("candidates", [])
    if not candidates:
        raise RuntimeError(f"No Gemini candidates returned: {data}")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts).strip()
    if not text:
        raise RuntimeError(f"Gemini returned an empty response: {data}")
    return text


def answer_with_rag(query: str, query_template: str = DEFAULT_QUERY_TEMPLATE, show_sources: bool = False):
    idx = _get_index()
    qe = idx.as_query_engine(response_mode="tree_summarize", query_template=query_template, verbose=False)
    result = qe.query(query)

    print("\n--- Answer ---\n")
    print(str(result), "\n")

    if show_sources:
        for src in getattr(result, "source_nodes", []):
            sec = src.node.metadata.get("section", "Unknown")
            path = src.node.metadata.get("path", sec)
            print(f"[{sec} | {path}]")
            print(src.node.text.strip(), "\n")


def answer_with_context(user_prompt: str, context_docs: List[SimpleDocument], query_template: str = DEFAULT_QUERY_TEMPLATE) -> str:
    if not _get_api_key():
        raise RuntimeError("Gemini API key not set. Export GEMINI_API_KEY before calling the LLM.")

    context_str = "\n\n".join(doc.text for doc in context_docs)
    full_prompt = query_template.format(context_str=context_str, query_str=user_prompt)
    return _generate_with_gemini(full_prompt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG toolkit: retrieve vs answer")
    parser.add_argument("--mode", choices=["retrieve", "rag_answer", "llm_with_context"], required=True, help="What to do")
    parser.add_argument("--query", "-q", help="For `retrieve` or `rag_answer`, your query")
    parser.add_argument("--prompt", "-p", help="For `llm_with_context`, your LLM prompt")
    parser.add_argument("--protocol", help="Optional protocol DOCX path to use instead of auto-discovery")
    parser.add_argument("--show-sources", action="store_true", help="Print retrieved source chunks for rag_answer")
    args = parser.parse_args()

    if args.protocol:
        if not os.path.exists(args.protocol):
            raise FileNotFoundError(args.protocol)
        PROTOCOL_DOC_PATH = args.protocol

    if args.mode == "retrieve":
        docs = retrieve_context(args.query)
        for i, d in enumerate(docs, 1):
            print(f"--- Chunk {i} [{d.metadata}] ---")
            print(d.text, "\n")

    elif args.mode == "rag_answer":
        answer_with_rag(args.query, show_sources=args.show_sources)

    elif args.mode == "llm_with_context":
        docs = retrieve_context(args.prompt)
        ans = answer_with_context(args.prompt, [d.doc for d in docs])
        print("\n=== LLM Answer with Context ===\n")
        print(ans)
