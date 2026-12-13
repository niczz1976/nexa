from functools import lru_cache
from typing import Any
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llm import generate_llm_response

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

RAG_SYSTEM_PROMPT = """You are Nexa, a precise document question-answering assistant.
Answer the user's question using ONLY the provided context passages from uploaded documents.
Rules:
1. Rely strictly on the facts in the provided context. Do not guess or invent outside details.
2. If the provided context does not contain enough information to answer the question, reply clearly: "I could not find that information in the uploaded documents."
3. Keep your answer clear, accurate, and concise, and mention the source file name when helpful."""


def split_text_into_chunks(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[str]:
    """
    Split a long string of document text into smaller overlapping chunks.
    Tries paragraph breaks first, then line breaks, spaces, and characters.
    """
    cleaned_text = text.strip()
    if not cleaned_text:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_text(cleaned_text)
    return [chunk.strip() for chunk in chunks if chunk.strip()]


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """
    Load and cache the Hugging Face embedding model once so repeated requests stay fast.
    """
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def generate_chunk_embeddings(chunks: list[str]) -> list[list[float]]:
    """Convert a list of text chunks into normalized numerical embedding vectors."""
    if not chunks:
        return []

    embedding_model = get_embedding_model()
    return embedding_model.embed_documents(chunks)


def generate_query_embedding(query: str) -> list[float]:
    """Convert a single user question into a numerical embedding vector."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    embedding_model = get_embedding_model()
    return embedding_model.embed_query(cleaned_query)


def build_rag_context(matches: list[dict[str, Any]]) -> str:
    """Format retrieved FAISS chunk dictionaries into a numbered context block for the LLM."""
    if not matches:
        return "No relevant context chunks were retrieved."

    formatted_blocks: list[str] = []
    for idx, item in enumerate(matches, start=1):
        source = item.get("source", "unknown")
        chunk_index = item.get("chunk_index", -1)
        content = item.get("content", "").strip()
        formatted_blocks.append(
            f"[Source {idx}: {source} | Chunk {chunk_index}]\n{content}"
        )

    return "\n\n".join(formatted_blocks)


def generate_rag_answer(question: str, matches: list[dict[str, Any]]) -> str:
    """Generate a context-grounded answer using retrieved chunks and Meta Llama via OpenRouter."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    context_text = build_rag_context(matches)
    user_prompt = (
        f"Context:\n{context_text}\n\n"
        f"Question:\n{cleaned_question}\n\n"
        "Answer based only on the Context above:"
    )

    return generate_llm_response(
        prompt=user_prompt,
        system_prompt=RAG_SYSTEM_PROMPT,
        temperature=0.2,
    )