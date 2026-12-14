import re
import threading
from pathlib import Path
import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[a-z0-9\u0b80-\u0bff]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class HybridRAGEngine:
    """Lightweight Hybrid RAG combining FAISS dense search + Rank-BM25 sparse search (RRF)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._embedder_lock = threading.Lock()
        self.chunks: list[dict] = []
        self.indexed_files: dict[str, int] = {}
        self.bm25: BM25Okapi | None = None
        self.embedder = None
        self._embedder_attempted = False
        self.vectors: np.ndarray | None = None
        self.faiss_index = None

    def _load_embedder(self):
        with self._embedder_lock:
            if self._embedder_attempted:
                return
            self._embedder_attempted = True
            try:
                from sentence_transformers import SentenceTransformer
                try:
                    self.embedder = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
                except Exception:
                    self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception:
                self.embedder = None

    def index_file(self, file_path: Path, rebuild: bool = True, load_dense: bool = True) -> int:
        new_chunks = []
        if file_path.suffix.lower() == ".pdf":
            reader = PdfReader(str(file_path))
            for idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    new_chunks.append({"source": file_path.name, "page": f"p. {idx}", "text": text[:1200]})
        else:
            text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
            for idx in range(0, len(text), 900):
                piece = text[idx : idx + 900].strip()
                if piece:
                    new_chunks.append({"source": file_path.name, "page": f"chunk {idx // 900 + 1}", "text": piece})

        with self._lock:
            self.chunks = [c for c in self.chunks if c["source"] != file_path.name]
            self.chunks.extend(new_chunks)
            self.indexed_files[file_path.name] = len(new_chunks)
        if rebuild:
            self._rebuild_indices(load_dense=False)
            if load_dense:
                if self.embedder is not None:
                    self._rebuild_indices(load_dense=True)
                else:
                    self.warmup_dense_async()
        return len(new_chunks)

    def list_docs(self) -> list[dict]:
        with self._lock:
            return [{"name": name, "chunks": count} for name, count in self.indexed_files.items()]

    def rebuild_bm25(self) -> None:
        self._rebuild_indices(load_dense=False)

    def warmup_dense_async(self) -> None:
        with self._lock:
            if getattr(self, "_warmup_running", False):
                return
            self._warmup_running = True
        thread = threading.Thread(target=self._warmup_worker, daemon=True)
        thread.start()

    def _warmup_worker(self) -> None:
        try:
            self._rebuild_indices(load_dense=True)
        finally:
            with self._lock:
                self._warmup_running = False

    def _rebuild_indices(self, load_dense: bool = True) -> None:
        with self._lock:
            if not self.chunks:
                self.bm25 = None
                self.vectors = None
                self.faiss_index = None
                return
            snapshot_chunks = list(self.chunks)
            tokenized = [_tokenize(c["text"]) or ["empty"] for c in snapshot_chunks]
            self.bm25 = BM25Okapi(tokenized)

        if not load_dense:
            return

        self._load_embedder()
        if self.embedder is not None:
            with self._lock:
                snapshot_chunks = list(self.chunks)
            if not snapshot_chunks:
                return
            vecs = np.asarray(
                self.embedder.encode([c["text"] for c in snapshot_chunks], normalize_embeddings=True),
                dtype="float32",
            )
            faiss_idx = None
            try:
                import faiss
                index = faiss.IndexFlatIP(vecs.shape[1])
                index.add(vecs)
                faiss_idx = index
            except Exception:
                faiss_idx = None
            with self._lock:
                if len(self.chunks) == len(snapshot_chunks):
                    self.vectors = vecs
                    self.faiss_index = faiss_idx

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        with self._lock:
            if not self.chunks or self.bm25 is None:
                return []
            chunks = list(self.chunks)
            bm25 = self.bm25
            embedder = self.embedder
            vectors = self.vectors
            faiss_index = self.faiss_index

        q_tokens = _tokenize(query)
        bm25_scores = bm25.get_scores(q_tokens)
        bm25_ranks = np.argsort(-bm25_scores)

        rrf_scores = {int(i): 1.0 / (60 + rank + 1) for rank, i in enumerate(bm25_ranks)}

        if embedder is not None and vectors is not None and len(vectors) == len(chunks):
            q_vec = np.asarray(embedder.encode([query], normalize_embeddings=True), dtype="float32")
            if faiss_index is not None:
                k = min(len(chunks), max(top_k * 2, len(chunks)))
                _, indices = faiss_index.search(q_vec, k)
                dense_ranks = [int(idx) for idx in indices[0] if 0 <= idx < len(chunks)]
            else:
                dense_scores = vectors @ q_vec[0]
                dense_ranks = [int(idx) for idx in np.argsort(-dense_scores)]
            for rank, i in enumerate(dense_ranks):
                rrf_scores[i] = rrf_scores.get(i, 0.0) + 1.0 / (60 + rank + 1)

        ranked_ids = sorted(rrf_scores, key=lambda idx: rrf_scores[idx], reverse=True)[:top_k]
        return [chunks[i] for i in ranked_ids]
