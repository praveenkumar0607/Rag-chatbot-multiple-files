import os
import logging
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.chat_models import ChatOpenAI
from langchain_core.documents import Document

load_dotenv()
logging.basicConfig(level=logging.INFO)

VECTOR_DB_PATH = "vector_store"

class RAGPipeline:
    def __init__(self, vector_store_path=VECTOR_DB_PATH):
        self.vector_store_path = vector_store_path

        self.embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        openrouter_key = os.getenv("OPENROUTER_API_KEY")
        if not openrouter_key:
            raise ValueError("OPENROUTER_API_KEY not found in environment variables.")

        self.llm = ChatOpenAI(
            model_name="deepseek/deepseek-r1-0528-qwen3-8b:free",
            openai_api_key=openrouter_key,
            openai_api_base="https://openrouter.ai/api/v1",
            temperature=0.0,
            max_tokens=512,
            default_headers={
                "HTTP-Referer": "http://localhost:8000",
                "X-Title": "FastAPI RAG Pipeline"
            }
        )

        if os.path.exists(vector_store_path) and os.listdir(vector_store_path):
            logging.info("Loading existing FAISS index...")
            self.vector_store = FAISS.load_local(
                vector_store_path,
                self.embedding_model,
                allow_dangerous_deserialization=True
            )
        else:
            logging.info("Creating new empty FAISS index...")
            texts = ["dummy"]
            self.vector_store = FAISS.from_texts(texts, self.embedding_model)
            self.vector_store.delete(list(self.vector_store.index_to_docstore_id.keys()))

    def load_and_process_documents(self, file_paths):
        all_docs = []
        for path in file_paths:
            ext = os.path.splitext(path)[1].lower()
            text = ""
            if ext == ".pdf":
                try:
                    reader = PdfReader(path)
                    text = "\n".join([p.extract_text() for p in reader.pages if p.extract_text()])
                except Exception as e:
                    logging.error(f"Error reading PDF {path}: {e}")
                    continue
            else:
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        text = f.read()
                except Exception as e:
                    logging.error(f"Error reading text file {path}: {e}")
                    continue

            splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
            chunks = splitter.split_text(text)
            docs = [Document(page_content=c, metadata={"source": os.path.basename(path)}) for c in chunks]
            all_docs.extend(docs)

        if all_docs:
            self.vector_store.add_documents(all_docs)
            self.vector_store.save_local(self.vector_store_path)
            logging.info(f"FAISS index updated with {len(all_docs)} new chunks.")

    def ask(self, query):
        if not self.vector_store.index_to_docstore_id:
            return "No documents have been processed. Please upload files first.", []

        docs = self.vector_store.similarity_search(query, k=3)
        context = "\n\n".join([d.page_content for d in docs])

        prompt = f"Use only the following context to answer the question. If the answer is not in the context, say 'I cannot find the answer in the provided documents.' Do not make up an answer.\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"

        response = self.llm.invoke(prompt)
        answer = response.content

        # --- CHANGE FOR ROBUSTNESS ---
        # Use .get() to avoid a KeyError if a document has no 'source' in its metadata
        sources = list(set([d.metadata.get("source", "Unknown Source") for d in docs]))
        # --- END OF CHANGE ---

        return answer, sources