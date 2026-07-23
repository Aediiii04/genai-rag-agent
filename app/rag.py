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
vector_db = None

def process_pdf(file_path: str):
    global vector_db
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)
    
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="pdf_rag"
    )
    return len(chunks)

def process_text(text: str, source_name: str = "Quick note"):
    """Add a short user note to the active retrieval collection."""
    global vector_db
    document = Document(page_content=text, metadata={"source": source_name})
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents([document])

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="pdf_rag"
    )
    return len(chunks)

def get_context(query: str, k: int = 3) -> str:
    global vector_db
    if vector_db is None:
        return ""
    
    results = vector_db.similarity_search(query, k=k)
    context_str = "\n---\n".join([doc.page_content for doc in results])
    return context_str
