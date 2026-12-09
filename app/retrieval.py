"""Vector indexing, team-filtered retrieval, and cross-encoder reranking."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import CrossEncoder

from app.config import Settings, get_settings
from app.ingestion import DocumentChunk, DocumentMeta, ParsedCorpus, load_corpus, slugify


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved and reranked chunk with relevance score."""

    chunk_id: str
    doc_id: str
    title: str
    team: str
    date: str
    version: str
    chapter: str
    section: str
    text: str
    raw_text: str
    score: float


class KnowledgeStore:
    """Server-side RBAC-enforced vector store + section lookup + reranker."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        chunk_mode: Optional[Literal["subsection", "chapter"]] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.chunk_mode: Literal["subsection", "chapter"] = chunk_mode or self.settings.chunk_mode
        self.collection_name = collection_name or f"knowledge_{self.chunk_mode}"

        self.corpus: ParsedCorpus = load_corpus(self.settings.docs_dir, chunk_mode=self.chunk_mode)

        Path(self.settings.chroma_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=self.settings.chroma_dir)
        self._embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=self.settings.embedding_model
        )
        self._reranker = CrossEncoder(self.settings.reranker_model)
        self._collection = self._build_or_load_collection()

    def _build_or_load_collection(self):
        """Rebuild the collection cleanly from active corpus documents."""
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass

        collection = self._client.create_collection(
            name=self.collection_name,
            embedding_function=self._embed_fn,
            metadata={"hnsw:space": "cosine"},
        )
        if self.corpus.chunks:
            collection.add(
                ids=[c.chunk_id for c in self.corpus.chunks],
                documents=[c.text for c in self.corpus.chunks],
                metadatas=[
                    {
                        "doc_id": c.doc_id,
                        "title": c.title,
                        "team": c.team,
                        "date": c.date,
                        "version": c.version,
                        "chapter": c.chapter,
                        "section": c.section,
                        "section_slug": c.section_slug,
                    }
                    for c in self.corpus.chunks
                ],
            )
        return collection

    def search(
        self,
        query: str,
        allowed_teams: tuple[str, ...],
        top_k: Optional[int] = None,
        top_n: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        """Search vector store with strict team pre-filtering and cross-encoder reranking."""
        k = top_k or self.settings.top_k_retrieve
        n = top_n or self.settings.top_n_rerank

        results = self._collection.query(
            query_texts=[query],
            n_results=k,
            where={"team": {"$in": list(allowed_teams)}},
            include=["documents", "metadatas"],
        )

        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        ids = (results.get("ids") or [[]])[0]
        if not docs:
            return []

        pairs = [(query, doc_text) for doc_text in docs]
        scores = self._reranker.predict(pairs)

        ranked: list[RetrievedChunk] = []
        for chunk_id, doc_text, meta, score in zip(ids, docs, metas, scores):
            section_obj = self.corpus.sections.get(
                (str(meta["doc_id"]), str(meta["section_slug"]))
            )
            raw_text = section_obj.raw_text if section_obj else doc_text
            ranked.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    doc_id=str(meta["doc_id"]),
                    title=str(meta["title"]),
                    team=str(meta["team"]),
                    date=str(meta["date"]),
                    version=str(meta["version"]),
                    chapter=str(meta["chapter"]),
                    section=str(meta["section"]),
                    text=str(doc_text),
                    raw_text=raw_text,
                    score=float(score),
                )
            )

        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:n]

    def get_document_section(
        self,
        doc_id: str,
        section: str,
        allowed_teams: tuple[str, ...],
    ) -> Optional[DocumentChunk]:
        """Fetch a specific section only if the document exists AND is allowed for the team.

        Returns None identically for both missing and restricted documents.
        """
        meta = self.corpus.documents.get(doc_id)
        if not meta or meta.team not in allowed_teams:
            return None

        target_slug = slugify(section)
        direct = self.corpus.sections.get((doc_id, target_slug))
        if direct:
            return direct

        # Fallback: match subsection prefix/number like '5.3' against '5.3 Working Abroad'
        for (d_id, s_slug), chunk in self.corpus.sections.items():
            if d_id == doc_id and (
                s_slug.startswith(target_slug) or target_slug in s_slug
            ):
                return chunk
        return None

    def list_sources(self, allowed_teams: tuple[str, ...]) -> list[DocumentMeta]:
        """Return metadata for active documents visible to the caller's team."""
        visible = [
            meta
            for meta in self.corpus.documents.values()
            if meta.team in allowed_teams
        ]
        visible.sort(key=lambda m: (m.team, m.title))
        return visible
