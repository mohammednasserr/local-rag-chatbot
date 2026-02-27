import fitz
from docx import Document
from sentence_transformers import SentenceTransformer
import chromadb
import os
import uuid

embedder = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.Client()
collection = client.get_or_create_collection("docs")


def read_pdf(path):
    """Extract text from PDF"""
    doc = fitz.open(path)
    text = "\n".join([str(page.get_text()) for page in doc])
    doc.close()
    return text


def read_docx(path):
    """Extract text from DOCX"""
    doc = Document(path)
    text = "\n".join(para.text for para in doc.paragraphs)
    return text


def chunk_text(text, size=500, overlap=100):
    """Split text into overlapping chunks"""
    if not text or len(text.strip()) == 0:
        return []
    
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i:i+size]
        if chunk.strip():
            chunks.append(chunk)
        i += size - overlap
    return chunks


def ingest_file(path):
    """Ingest PDF or DOCX file into vector database"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    
    # Extract text
    if path.lower().endswith(".pdf"):
        text = read_pdf(path)
    elif path.lower().endswith(".docx"):
        text = read_docx(path)
    else:
        raise ValueError("Unsupported file type. Use PDF or DOCX.")

    if not text or len(text.strip()) == 0:
        raise ValueError("Document is empty or has no text.")

    # Chunk text
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("Could not extract chunks from document.")

    # Generate embeddings
    embeddings = embedder.encode(chunks).tolist()

    # Store in database
    
    doc_id = uuid.uuid4().hex
    ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
    collection.add(documents=chunks, embeddings=embeddings, ids=ids)