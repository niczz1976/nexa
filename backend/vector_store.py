from pathlib import Path
from typing import Any
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rag_pipeline import get_embedding_model

BASE_DIR = Path(__file__).resolve().parent.parent
FAISS_INDEX_DIR = BASE_DIR / "data" / "faiss_index"


def index_exists() -> bool:
    """Return True if a saved FAISS index already exists on disk."""
    return (FAISS_INDEX_DIR / "index.faiss").exists() and (
        FAISS_INDEX_DIR / "index.pkl"
    ).exists()


def load_vector_store() -> FAISS | None:
    """Load an existing FAISS vector store from disk, or return None if none exists yet."""
    if not index_exists():
        return None

    embedding_model = get_embedding_model()
    return FAISS.load_local(
        folder_path=str(FAISS_INDEX_DIR),
        embeddings=embedding_model,
        allow_dangerous_deserialization=True,
    )


def _get_all_stored_documents(vector_store: FAISS) -> list[Document]:
    """Extract all stored LangChain Document objects from a FAISS docstore."""
    docstore_dict = getattr(vector_store.docstore, "_dict", {})
    return [doc for doc in docstore_dict.values() if isinstance(doc, Document)]


def list_indexed_sources() -> list[dict[str, Any]]:
    """Return unique indexed source filenames and how many chunks each has in FAISS."""
    vector_store = load_vector_store()
    if vector_store is None:
        return []

    counts_by_source: dict[str, int] = {}
    for doc in _get_all_stored_documents(vector_store):
        source = str(doc.metadata.get("source", "unknown"))
        counts_by_source[source] = counts_by_source.get(source, 0) + 1

    return [
        {"filename": source, "chunks": chunk_total}
        for source, chunk_total in sorted(counts_by_source.items())
    ]


def add_chunks_to_vector_store(chunks: list[str], source_filename: str) -> int:
    """
    Create or update the local FAISS index with new document chunks and save it to disk.
    Replaces any prior chunks from the same source_filename so re-uploading avoids duplicates.
    Returns the total number of indexed vectors currently stored in FAISS.
    """
    if not chunks:
        raise ValueError("Cannot add empty chunks to the FAISS vector store.")

    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    embedding_model = get_embedding_model()

    new_documents = [
        Document(
            page_content=chunk,
            metadata={"source": source_filename, "chunk_index": idx},
        )
        for idx, chunk in enumerate(chunks)
    ]

    existing_store = load_vector_store()

    if existing_store is not None:
        retained_docs = [
            doc
            for doc in _get_all_stored_documents(existing_store)
            if doc.metadata.get("source") != source_filename
        ]
        merged_docs = retained_docs + new_documents
        vector_store = FAISS.from_documents(merged_docs, embedding_model)
    else:
        vector_store = FAISS.from_documents(new_documents, embedding_model)

    vector_store.save_local(str(FAISS_INDEX_DIR))
    return vector_store.index.ntotal


def retrieve_relevant_chunks(query: str, top_k: int = 3) -> list[dict[str, Any]]:
    """
    Embed the user query and retrieve the top_k closest chunks from FAISS.
    Note: FAISS uses Euclidean (L2) distance by default, so a lower score means closer meaning.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Query cannot be empty.")

    vector_store = load_vector_store()
    if vector_store is None:
        raise FileNotFoundError(
            "No FAISS index found. Please upload at least one document first."
        )

    safe_k = min(top_k, vector_store.index.ntotal)
    if safe_k <= 0:
        return []

    results_with_scores = vector_store.similarity_search_with_score(
        cleaned_query, k=safe_k
    )

    retrieved_items: list[dict[str, Any]] = []
    for doc, score in results_with_scores:
        retrieved_items.append(
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "chunk_index": doc.metadata.get("chunk_index", -1),
                "distance_score": round(float(score), 4),
            }
        )

    return retrieved_items