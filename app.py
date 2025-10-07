import os
import shutil
import logging
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine, Column, Integer, String, Text, Table, MetaData
from sqlalchemy.exc import IntegrityError
from pypdf import PdfReader
from rag_pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO)

app = FastAPI(title="RAG API", version="1.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

UPLOAD_DIR = "uploaded_files"
VECTOR_STORE_DIR = "vector_store"
DB_FILE = os.getenv("METADATA_DB", "sqlite:///./metadata.db")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

engine = create_engine(DB_FILE, connect_args={"check_same_thread": False} if DB_FILE.startswith("sqlite") else {})
metadata = MetaData()
documents_table = Table(
    "documents",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("doc_key", String(255), unique=True, nullable=False),
    Column("filename", String(1024), nullable=False),
    Column("status", String(50), nullable=False),
    Column("pages", Integer, nullable=True),
    Column("note", Text, nullable=True),
)
metadata.create_all(engine)

rag_pipeline: Optional[RAGPipeline] = None
MAX_FILES = 20
MAX_PAGES = 1000

def insert_doc_metadata(doc_key, filename, status="processed", pages=None, note=None):
    ins = documents_table.insert().values(doc_key=doc_key, filename=filename, status=status, pages=pages, note=note)
    with engine.begin() as conn:
        try:
            conn.execute(ins)
        except IntegrityError:
            upd = documents_table.update().where(documents_table.c.doc_key==doc_key).values(status=status, pages=pages, note=note)
            conn.execute(upd)

def get_all_documents():
    with engine.connect() as conn:
        rows = conn.execute(documents_table.select()).all()
    # The row object from SQLAlchemy 2.0+ is a KeyedTuple, convert to dict
    return [row._asdict() for row in rows]

@app.on_event("startup")
def startup_event():
    global rag_pipeline
    rag_pipeline = RAGPipeline(vector_store_path=VECTOR_STORE_DIR)

@app.get("/", tags=["General"])
async def read_root():
    return {"message": "Welcome to RAG API! Use /docs for Swagger UI."}

@app.post("/upload-documents/", tags=["Documents"])
async def upload_documents(files: List[UploadFile] = File(...)):
    global rag_pipeline
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Too many files. Maximum {MAX_FILES}.")

    # It's better to clear contents rather than the directory itself if it's managed
    for filename in os.listdir(UPLOAD_DIR):
        file_path = os.path.join(UPLOAD_DIR, filename)
        os.remove(file_path)

    saved_paths = []
    for file in files:
        filename = file.filename
        if not (filename.lower().endswith(".pdf") or filename.lower().endswith(".txt")):
            logging.warning(f"Skipping unsupported file type: {filename}")
            continue
        
        file_path = os.path.join(UPLOAD_DIR, filename)
        try:
            with open(file_path, "wb") as out:
                shutil.copyfileobj(file.file, out)
        finally:
            file.file.close()

        pages = None
        if filename.lower().endswith(".pdf"):
            try:
                reader = PdfReader(file_path)
                pages = len(reader.pages)
                if pages > MAX_PAGES:
                    os.remove(file_path)
                    raise HTTPException(status_code=400, detail=f"{filename} exceeds max pages ({MAX_PAGES}).")
            except Exception as e:
                os.remove(file_path)
                raise HTTPException(status_code=400, detail=f"Could not process PDF {filename}: {e}")
        
        insert_doc_metadata(doc_key=filename, filename=filename, status="uploaded", pages=pages)
        saved_paths.append(file_path)

    if not saved_paths:
        raise HTTPException(status_code=400, detail="No valid files to process.")

    rag_pipeline.load_and_process_documents(saved_paths)
    for p in saved_paths:
        doc_key = os.path.basename(p)
        # Update status after processing
        with engine.begin() as conn:
             upd = documents_table.update().where(documents_table.c.doc_key==doc_key).values(status="processed")
             conn.execute(upd)

    return {"message": "Documents uploaded and processed", "processed_files": [os.path.basename(p) for p in saved_paths]}

@app.post("/query/", tags=["Query"])
async def query_documents(query: str = Form(...)):
    global rag_pipeline
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="System is not ready. Please wait a moment.")
    
    answer, sources = rag_pipeline.ask(query)
    return {"query": query, "answer": answer, "sources": sources}

@app.get("/documents/", tags=["Documents"])
async def get_documents():
    docs = get_all_documents()
    return {"documents": docs}

@app.post("/reset/", tags=["General"])
async def reset_system():
    global rag_pipeline
    # Clear directories
    if os.path.exists(UPLOAD_DIR):
        shutil.rmtree(UPLOAD_DIR)
    if os.path.exists(VECTOR_STORE_DIR):
        shutil.rmtree(VECTOR_STORE_DIR)
    
    # Recreate directories
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    
    # Clear database table
    with engine.begin() as conn:
        conn.execute(documents_table.delete())
        
    # Re-initialize the RAG pipeline
    rag_pipeline = RAGPipeline(vector_store_path=VECTOR_STORE_DIR)
    
    logging.info("System has been reset.")
    return {"message": "System reset successfully."}