import os
from pathlib import Path
import shutil
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from document_loader import extract_text_from_file
from llm import DEFAULT_LLAMA_MODEL, generate_llm_response
from rag_pipeline import generate_rag_answer, split_text_into_chunks
from vector_store import (
    FAISS_INDEX_DIR,
    add_chunks_to_vector_store,
    list_indexed_sources,
    retrieve_relevant_chunks,
)

app = FastAPI(
    title="Nexa Document RAG Chatbot API",
    description="Backend API for Nexa to upload documents and answer questions using RAG.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data" / "uploaded_files"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Question or search text")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of chunks to retrieve")


class DirectLlmRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Prompt sent directly to Meta Llama")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question about uploaded documents")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of context chunks to retrieve")


@app.get("/")
def read_root():
    return {"app": "Nexa", "status": "ok", "message": "Nexa backend is running."}


@app.get("/health")
def health_check():
    return {"app": "Nexa", "status": "healthy", "phase": 12}


@app.get("/documents")
def get_indexed_documents():
    try:
        sources = list_indexed_sources()
        total_chunks = sum(item["chunks"] for item in sources)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load indexed documents: {str(e)}")

    return {
        "app": "Nexa",
        "status": "ok",
        "total_chunks": total_chunks,
        "documents": sources,
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file name provided.")

    safe_filename = Path(file.filename).name
    file_ext = Path(safe_filename).suffix.lower()

    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file_ext}'. Allowed types: .pdf, .docx, .txt",
        )

    destination_path = UPLOAD_DIR / safe_filename

    try:
        with destination_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
    finally:
        await file.close()

    try:
        extracted_text = extract_text_from_file(destination_path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read document: {str(e)}")

    chunks = split_text_into_chunks(extracted_text, chunk_size=500, chunk_overlap=100)

    try:
        total_indexed_vectors = add_chunks_to_vector_store(chunks, safe_filename)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to store vectors in FAISS: {str(e)}")

    return {
        "app": "Nexa",
        "status": "indexed",
        "filename": safe_filename,
        "file_type": file_ext,
        "character_count": len(extracted_text),
        "chunks_added": len(chunks),
        "total_vectors_in_faiss": total_indexed_vectors,
        "faiss_index_path": str(FAISS_INDEX_DIR),
    }


@app.post("/retrieve")
def retrieve_documents(request: RetrieveRequest):
    try:
        matches = retrieve_relevant_chunks(query=request.query, top_k=request.top_k)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")

    return {
        "app": "Nexa",
        "status": "retrieved",
        "query": request.query,
        "results_count": len(matches),
        "matches": matches,
    }


@app.post("/ask-llm")
def ask_llm_direct(request: DirectLlmRequest):
    try:
        reply = generate_llm_response(prompt=request.prompt)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OpenRouter LLM request failed: {str(e)}")

    active_model = os.getenv("OPENROUTER_MODEL", DEFAULT_LLAMA_MODEL)
    return {
        "app": "Nexa",
        "status": "success",
        "model": active_model,
        "reply": reply,
    }


@app.post("/chat")
def chat_with_documents(request: ChatRequest):
    try:
        matches = retrieve_relevant_chunks(query=request.question, top_k=request.top_k)
        answer = generate_rag_answer(question=request.question, matches=matches)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG chat failed: {str(e)}")

    active_model = os.getenv("OPENROUTER_MODEL", DEFAULT_LLAMA_MODEL)
    return {
        "app": "Nexa",
        "status": "answered",
        "model": active_model,
        "question": request.question,
        "answer": answer,
        "sources": matches,
    }