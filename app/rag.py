import os
import hashlib
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

load_dotenv()

hf_token = os.getenv("HF_TOKEN")
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"token": hf_token} if hf_token else {}
)

vector_dbs: dict[str, Chroma] = {}

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)


def _normalize_chat_id(chat_id: str | None) -> str:
    return (chat_id or "default").strip() or "default"


def _collection_name(chat_id: str) -> str:
    digest = hashlib.sha256(chat_id.encode("utf-8")).hexdigest()[:24]
    return f"chat_{digest}"


def clear_documents(chat_id: str | None = None):
    """Delete one chat's in-memory collection (or all collections if chat_id is None)."""
    if chat_id is None:
        for db in list(vector_dbs.values()):
            try:
                db.delete_collection()
            except Exception:
                pass
        vector_dbs.clear()
        return

    key = _normalize_chat_id(chat_id)
    db = vector_dbs.pop(key, None)
    if db is not None:
        try:
            db.delete_collection()
        except Exception:
            pass


def process_pdf(file_path: str, source_name: str | None = None, chat_id: str = "default") -> int:
    key = _normalize_chat_id(chat_id)
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    if source_name:
        for doc in docs:
            doc.metadata["source"] = source_name

    splits = [
        chunk for chunk in text_splitter.split_documents(docs)
        if chunk.page_content and chunk.page_content.strip()
    ]
    if not splits:
        return 0

    clear_documents(key)
    vector_dbs[key] = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        collection_name=_collection_name(key)
    )
    return len(splits)


def process_text(text: str, name: str = "Quick note", chat_id: str = "default") -> int:
    if not text or not text.strip():
        return 0

    key = _normalize_chat_id(chat_id)
    doc = Document(page_content=text.strip(), metadata={"source": name})
    splits = [
        chunk for chunk in text_splitter.split_documents([doc])
        if chunk.page_content and chunk.page_content.strip()
    ]
    if not splits:
        return 0

    if key not in vector_dbs:
        vector_dbs[key] = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            collection_name=_collection_name(key)
        )
    else:
        vector_dbs[key].add_documents(splits)
    return len(splits)


def get_context(query: str, chat_id: str = "default", k: int = 3) -> str:
    key = _normalize_chat_id(chat_id)
    db = vector_dbs.get(key)
    if db is None or not query or not query.strip():
        return ""
    results = db.similarity_search(query, k=k)
    return "\n\n".join(doc.page_content for doc in results)