# ⚖️ AI-Powered Indian Government Grievance Assistant

An intermediate-level Generative AI application built to automate and streamline public grievance redressal using **RAG (Retrieval-Augmented Generation)**.

## 🚀 Overview
This project uses **LangChain** and **Groq (Llama 3.3)** to provide citizens with instant, policy-grounded information regarding Indian Government rules and penalties. By using a local vector store, the assistant ensures high accuracy and eliminates AI hallucinations.

## 🛠️ Tech Stack
- **LLM:** Groq Llama-3.3-70b (High-speed LPU Inference)
- **Orchestration:** LangChain
- **Vector Database:** FAISS
- **Embeddings:** HuggingFace (all-MiniLM-L6-v2)
- **Interface:** Streamlit

## 📂 Features
- **Real-time Interaction:** Fast response generation using Groq.
- **Policy-Grounded:** Answers are based strictly on a provided PDF of Government Rules.
- **Interactive UI:** Clean, chat-based web interface.

## 🔧 Setup Instructions
1. Clone the repo: `git clone https://github.com/Pradeep3072/Grievance-Assistant.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Add your Groq API Key to a `.env` file: `GROQ_API_KEY=your_key_here`
4. Run `python src/ingest.py` to index the data.
5. Launch the app: `streamlit run app.py`