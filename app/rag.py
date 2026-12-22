import os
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

COLLECTION_NAME = "workspace_docs"
vector_db = None

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)


def clear_documents():
    """Delete the active in-memory collection so old chunks don't mix into new uploads."""
    global vector_db
    if vector_db is not None:
        try:
            vector_db.delete_collection()
        except Exception:
            pass
        vector_db = None


def process_pdf(file_path: str, source_name: str | None = None) -> int:
    global vector_db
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

    clear_documents()
    vector_db = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        collection_name=COLLECTION_NAME
    )
    return len(splits)


def process_text(text: str, name: str = "Quick note") -> int:
    global vector_db
    if not text or not text.strip():
        return 0

    doc = Document(page_content=text.strip(), metadata={"source": name})
    splits = [
        chunk for chunk in text_splitter.split_documents([doc])
        if chunk.page_content and chunk.page_content.strip()
    ]
    if not splits:
        return 0

    if vector_db is None:
        vector_db = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            collection_name=COLLECTION_NAME
        )
    else:
        vector_db.add_documents(splits)
    return len(splits)


def get_context(query: str, k: int = 3) -> str:
    global vector_db
    if vector_db is None or not query or not query.strip():
        return ""
    results = vector_db.similarity_search(query, k=k)
    return "\n\n".join(doc.page_content for doc in results)