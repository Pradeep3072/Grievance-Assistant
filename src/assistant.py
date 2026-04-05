import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
# Updated Import for 2026 standards
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# Load API Key
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

def get_grievance_assistant():
    # Use the updated embedding class
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Load the Vector Store (FAISS)
    vector_db = FAISS.load_local(
        "data/vector_store/faiss_index", 
        embeddings, 
        allow_dangerous_deserialization=True
    )

    # UPDATED MODEL: llama-3.1-70b-versatile is decommissioned.
    # Use 'llama-3.3-70b-versatile' or 'llama3-70b-8192'
    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile", 
        temperature=0.2 
    )

    template = """You are an official Indian Government Grievance Assistant. 
    Use the following pieces of retrieved context to answer the user's complaint.
    If you don't know the answer based on the context, say that you don't know, 
    but suggest they visit 'pgportal.gov.in' for more help.
    
    Context: {context}
    User Grievance: {question}
    
    Helpful and Factual Response:"""

    QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_db.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
    )
    
    return qa_chain

if __name__ == "__main__":
    assistant = get_grievance_assistant()
    query = "what is pokemon?"
    response = assistant.invoke({"query": query})
    print(response["result"])