# Document Q&A RAG API

A robust, self-contained FastAPI application that implements a Retrieval-Augmented Generation (RAG) pipeline. This API allows users to upload PDF and TXT documents, process them into a searchable vector store, and ask questions to get context-aware answers from a Large Language Model (LLM).

Key Features: Document Upload supports both `.pdf` and `.txt` file formats. RAG Pipeline chunks documents, generates embeddings, and stores them in a FAISS vector store for efficient retrieval. LLM Integration allows connecting to various LLM providers (OpenRouter, Google Gemini, OpenAI). Persistent Metadata uses SQLite to track uploaded documents, their processing status, and metadata. RESTful API provides endpoints for uploading, querying, and managing documents. Resettable State endpoint completely resets the application's state (vector store, database, and uploaded files) for a clean start.

Architecture Overview:  
User Request → FastAPI Server  
- POST /upload-documents/ → Save files in `uploaded_files/` → RAG Pipeline → Chunk Documents, Generate Embeddings, Store in FAISS (`vector_store/`), Update Metadata in SQLite (`metadata.db`)  
- POST /query/ → RAG Pipeline → Embed Query, Similarity Search in FAISS, Augment Prompt with Context, Query External LLM API, Return Answer & Sources  
- GET /documents/ → Read from SQLite (`metadata.db`)  
- POST /reset/ → Clear `uploaded_files/`, `vector_store/`, and `metadata.db`

Setup and Installation: Prerequisites: Python 3.9+, Git. Clone the repository: `git clone <your-repository-url>` and `cd <your-repository-directory>`. Create a virtual environment (recommended). On macOS/Linux: `python3 -m venv venv` and `source venv/bin/activate`. On Windows: `python -m venv venv` and `.\venv\Scripts\activate`. Install dependencies: `pip install -r requirements.txt`. Configure environment variables by creating a `.env` file from `.env.example` and add your LLM API key.

Running the Application: Start the FastAPI server with `uvicorn app:app --reload`. Access the API at [http://127.0.0.1:8000](http://127.0.0.1:8000).

API Usage and Testing: The easiest way is via Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) or ReDoc: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc). Using curl: Upload documents: `curl -X POST "http://127.0.0.1:8000/upload-documents/" -F "files=@/path/to/your/document1.pdf" -F "files=@/path/to/your/document2.txt"`. Ask a question: `curl -X POST "http://127.0.0.1:8000/query/" -F "query=What is the main topic of the document?"`. List processed documents: `curl -X GET "http://127.0.0.1:8000/documents/"`. Reset the system: `curl -X POST "http://127.0.0.1:8000/reset/"`.

Running Tests: This project uses `pytest`. Run all tests: `pytest -v`. Run with coverage: `pytest --cov=app --cov-report=term-missing`.

Configuration for Different LLM Providers: Using OpenRouter (default), set `.env`: `OPENROUTER_API_KEY="sk-or-v1..."`. In `rag_pipeline.py`: `self.llm = ChatOpenAI(model_name="deepseek/deepseek-r1-0528-qwen3-8b:free", openai_api_key=os.getenv("OPENROUTER_API_KEY"), openai_api_base="https://openrouter.ai/api/v1", temperature=0.0, default_headers={"HTTP-Referer": "http://localhost:8000", "X-Title": "FastAPI RAG Pipeline"})`. Using Google Gemini, set `.env`: `GEMINI_API_KEY="AIzaSy..."`. In `rag_pipeline.py`: `from langchain_google_genai import ChatGoogleGenerativeAI` and `self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest", google_api_key=os.getenv("GEMINI_API_KEY"), temperature=0.0)`. Using OpenAI, set `.env`: `OPENAI_API_KEY="sk-..."`. In `rag_pipeline.py`: `from langchain_community.chat_models import ChatOpenAI` and `self.llm = ChatOpenAI(model_name="gpt-3.5-turbo", openai_api_key=os.getenv("OPENAI_API_KEY"), temperature=0.0)`.
