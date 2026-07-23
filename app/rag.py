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
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)
    vector_db = Chroma.from_documents(documents=splits, embedding=embeddings)
    return len(splits)

def process_text(text: str, name: str = "Quick note"):
    global vector_db
    doc = Document(page_content=text, metadata={"source": name})
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents([doc])
    if vector_db is None:
        vector_db = Chroma.from_documents(documents=splits, embedding=embeddings)
    else:
        vector_db.add_documents(splits)
    return len(splits)

def get_context(query: str):
    global vector_db
    if vector_db is None:
        return ""
    results = vector_db.similarity_search(query, k=3)
    return "\n\n".join([doc.page_content for doc in results])