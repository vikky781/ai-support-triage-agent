"""
Retriever module — corpus loading, heading-aware chunking, Gemini embeddings,
ChromaDB vector store with domain-filtered search.
"""
import os
import re
import time
import logging
from pathlib import Path
from typing import Optional

import tiktoken
import chromadb

from config import (
    DATA_DIR,
    INDEX_DIR,
    GEMINI_EMBEDDING_MODEL,
    EMBEDDING_DIMENSIONS,
    CHUNK_SIZE_TOKENS,
    CHUNK_OVERLAP_TOKENS,
    TOP_K_RETRIEVAL,
    CHROMA_COLLECTION,
    PRODUCT_AREA_MAP,
    GOOGLE_API_KEY,
)

logger = logging.getLogger(__name__)

# Token counter
_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken."""
    return len(_enc.encode(text))


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------
def load_corpus(data_dir: Path = DATA_DIR) -> list[dict]:
    """
    Walk the data/ directory, load all .md and .mdx files,
    and extract metadata (domain, subdirectory, title).

    Returns:
        List of dicts: {path, domain, subdirectory, title, content}
    """
    documents = []
    for root, _dirs, files in os.walk(data_dir):
        for fname in files:
            if not fname.endswith((".md", ".mdx")):
                continue
            fpath = Path(root) / fname
            # Skip index directory (our own vector store)
            if "index" in fpath.parts or "embeddings" in fpath.parts:
                continue

            try:
                content = fpath.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                logger.warning("Failed to read %s: %s", fpath, e)
                continue

            if not content.strip():
                continue

            # Extract metadata from file path
            rel = fpath.relative_to(data_dir)
            parts = rel.parts
            domain = parts[0] if parts else "unknown"  # hackerrank | claude | visa

            # Build subdirectory path for product area mapping
            subdir = "/".join(parts[:-1])  # e.g., "hackerrank/screen"

            # Extract title from first heading or filename
            title = fname.replace(".md", "").replace(".mdx", "").replace("-", " ").title()
            title_match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
            if title_match:
                title = title_match.group(1).strip()

            documents.append({
                "path": str(rel),
                "domain": domain,
                "subdirectory": subdir,
                "title": title,
                "content": content,
            })

    logger.info("Loaded %d documents from %s", len(documents), data_dir)
    return documents


# ---------------------------------------------------------------------------
# Heading-aware chunking
# ---------------------------------------------------------------------------
def chunk_document(doc: dict) -> list[dict]:
    """
    Split a document into chunks using heading-aware splitting.
    Each chunk keeps the parent heading context.

    Strategy:
    1. Split on ## and ### headings
    2. If a section is too long, split further on paragraphs
    3. Each chunk retains: title, heading hierarchy, domain metadata
    """
    content = doc["content"]
    title = doc["title"]
    domain = doc["domain"]
    subdir = doc["subdirectory"]
    path = doc["path"]

    chunks = []

    # Split on ## headings (level 2+)
    sections = re.split(r"\n(?=##\s)", content)

    for section in sections:
        section = section.strip()
        if not section:
            continue

        # Extract section heading
        heading_match = re.match(r"^(#{1,4})\s+(.+)$", section, re.MULTILINE)
        heading = heading_match.group(2).strip() if heading_match else title

        section_tokens = count_tokens(section)

        if section_tokens <= CHUNK_SIZE_TOKENS:
            # Section fits in one chunk
            chunk_text = f"Source: {title}\nSection: {heading}\n\n{section}"
            chunks.append({
                "text": chunk_text,
                "domain": domain,
                "subdirectory": subdir,
                "title": title,
                "heading": heading,
                "path": path,
                "tokens": count_tokens(chunk_text),
            })
        else:
            # Section too large — split on paragraphs
            paragraphs = section.split("\n\n")
            current_chunk = f"Source: {title}\nSection: {heading}\n\n"
            current_tokens = count_tokens(current_chunk)

            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                para_tokens = count_tokens(para)

                if current_tokens + para_tokens > CHUNK_SIZE_TOKENS and current_tokens > count_tokens(f"Source: {title}\nSection: {heading}\n\n"):
                    # Save current chunk and start new one
                    chunks.append({
                        "text": current_chunk.strip(),
                        "domain": domain,
                        "subdirectory": subdir,
                        "title": title,
                        "heading": heading,
                        "path": path,
                        "tokens": current_tokens,
                    })
                    current_chunk = f"Source: {title}\nSection: {heading} (continued)\n\n{para}\n\n"
                    current_tokens = count_tokens(current_chunk)
                else:
                    current_chunk += para + "\n\n"
                    current_tokens += para_tokens

            # Don't forget the last chunk
            if current_tokens > count_tokens(f"Source: {title}\nSection: {heading}\n\n"):
                chunks.append({
                    "text": current_chunk.strip(),
                    "domain": domain,
                    "subdirectory": subdir,
                    "title": title,
                    "heading": heading,
                    "path": path,
                    "tokens": current_tokens,
                })

    # Fallback: if no chunks produced (e.g., no headings), chunk the whole doc
    if not chunks and content.strip():
        chunk_text = f"Source: {title}\n\n{content}"
        chunks.append({
            "text": chunk_text,
            "domain": domain,
            "subdirectory": subdir,
            "title": title,
            "heading": title,
            "path": path,
            "tokens": count_tokens(chunk_text),
        })

    return chunks


def chunk_corpus(documents: list[dict]) -> list[dict]:
    """Chunk all documents in the corpus."""
    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_document(doc))
    logger.info("Created %d chunks from %d documents", len(all_chunks), len(documents))
    return all_chunks


# ---------------------------------------------------------------------------
# Local embedding function for ChromaDB (no API rate limits)
# ---------------------------------------------------------------------------
_local_model = None

def _get_local_model():
    """Lazy-load the local embedding model."""
    global _local_model
    if _local_model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading local embedding model (all-MiniLM-L6-v2)...")
        _local_model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Local embedding model loaded.")
    return _local_model


class LocalEmbeddingFunction(chromadb.EmbeddingFunction):
    """Local embedding function using sentence-transformers. No rate limits."""

    def __call__(self, input: chromadb.Documents) -> chromadb.Embeddings:
        """Embed texts locally using all-MiniLM-L6-v2."""
        model = _get_local_model()
        embeddings = model.encode(input, show_progress_bar=False, normalize_embeddings=True)
        return embeddings.tolist()


# ---------------------------------------------------------------------------
# Vector store management
# ---------------------------------------------------------------------------
class VectorStore:
    """ChromaDB vector store with domain-filtered retrieval."""

    def __init__(self, persist_dir: Path = INDEX_DIR):
        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.embed_fn = LocalEmbeddingFunction()

    def collection_exists(self) -> bool:
        """Check if the corpus collection already exists and has data."""
        try:
            col = self.client.get_collection(
                name=CHROMA_COLLECTION,
                embedding_function=self.embed_fn,
            )
            return col.count() > 0
        except Exception:
            return False

    def build_index(self, chunks: list[dict]) -> None:
        """
        Embed all chunks and store in ChromaDB.
        This is a one-time operation; the index is persisted to disk.
        """
        logger.info("Building vector index with %d chunks...", len(chunks))

        # Delete existing collection if it exists
        try:
            self.client.delete_collection(CHROMA_COLLECTION)
        except Exception:
            pass

        collection = self.client.create_collection(
            name=CHROMA_COLLECTION,
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

        # Add chunks in small batches to avoid overwhelming the embedding API
        batch_size = 50
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            ids = [f"chunk_{i + j}" for j in range(len(batch))]
            documents = [c["text"] for c in batch]
            metadatas = [
                {
                    "domain": c["domain"],
                    "subdirectory": c["subdirectory"],
                    "title": c["title"],
                    "heading": c["heading"],
                    "path": c["path"],
                }
                for c in batch
            ]

            collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
            )
            logger.info("Indexed batch %d-%d / %d", i, i + len(batch), len(chunks))

        logger.info("Index built successfully. Total chunks: %d", collection.count())

    def query(
        self,
        query_text: str,
        domain: Optional[str] = None,
        top_k: int = TOP_K_RETRIEVAL,
    ) -> list[dict]:
        """
        Query the vector store for relevant chunks.

        Args:
            query_text: The search query (ticket issue + subject).
            domain: Optional domain filter (hackerrank/claude/visa).
            top_k: Number of results to return.

        Returns:
            List of dicts with: text, domain, subdirectory, title, path, distance
        """
        collection = self.client.get_collection(
            name=CHROMA_COLLECTION,
            embedding_function=self.embed_fn,
        )

        where_filter = {"domain": domain} if domain else None

        results = collection.query(
            query_texts=[query_text],
            n_results=top_k,
            where=where_filter,
        )

        retrieved = []
        if results and results["documents"]:
            for idx, doc in enumerate(results["documents"][0]):
                metadata = results["metadatas"][0][idx] if results["metadatas"] else {}
                distance = results["distances"][0][idx] if results["distances"] else 0.0
                retrieved.append({
                    "text": doc,
                    "domain": metadata.get("domain", ""),
                    "subdirectory": metadata.get("subdirectory", ""),
                    "title": metadata.get("title", ""),
                    "path": metadata.get("path", ""),
                    "distance": distance,
                })

        return retrieved


def resolve_product_area(subdirectory: str) -> str:
    """
    Map a corpus subdirectory path to a product_area name.
    Falls back to the subdirectory basename if no mapping found.
    """
    # Try exact match first
    if subdirectory in PRODUCT_AREA_MAP:
        return PRODUCT_AREA_MAP[subdirectory]

    # Try progressively shorter paths
    parts = subdirectory.split("/")
    for i in range(len(parts), 0, -1):
        partial = "/".join(parts[:i])
        if partial in PRODUCT_AREA_MAP:
            return PRODUCT_AREA_MAP[partial]

    # Fallback: use the deepest subdirectory name
    if parts:
        return parts[-1].replace("-", "_")
    return "general_support"
