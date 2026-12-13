from pathlib import Path
from docx import Document
from pypdf import PdfReader


def load_txt(file_path: Path) -> str:
    """Read plain text from a .txt file using UTF-8 with fallback handling."""
    return file_path.read_text(encoding="utf-8", errors="ignore").strip()


def load_pdf(file_path: Path) -> str:
    """Extract text page by page from a .pdf file."""
    reader = PdfReader(str(file_path))
    pages_text: list[str] = []

    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            pages_text.append(extracted.strip())

    return "\n\n".join(pages_text).strip()


def load_docx(file_path: Path) -> str:
    """Extract text paragraph by paragraph from a .docx Word document."""
    doc = Document(str(file_path))
    paragraphs: list[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)

    return "\n\n".join(paragraphs).strip()


def extract_text_from_file(file_path: str | Path) -> str:
    """Detect file extension and extract clean text from PDF, DOCX, or TXT."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()

    if ext == ".txt":
        text = load_txt(path)
    elif ext == ".pdf":
        text = load_pdf(path)
    elif ext == ".docx":
        text = load_docx(path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    if not text:
        raise ValueError(
            f"No readable text found in '{path.name}'. If it is a scanned PDF image, OCR is required."
        )

    return text