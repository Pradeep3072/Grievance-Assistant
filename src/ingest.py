import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def create_vector_db():
    # 1. Load the PDF
    loader = PyPDFLoader("data/raw/government_rules.pdf")
    documents = loader.load()

    # 2. Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)

    # 3. Create Embeddings (Local & Free)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 4. Create and Save Vector Store
    vector_store = FAISS.from_documents(texts, embeddings)
    vector_store.save_local("data/vector_store/faiss_index")
    print("Vector Store Created Successfully!")

if __name__ == "__main__":
    create_vector_db()