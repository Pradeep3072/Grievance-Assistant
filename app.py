import streamlit as st
from src.assistant import get_grievance_assistant

# --- Page Configuration ---
st.set_page_config(
    page_title="Indian Govt Grievance Assistant",
    page_icon="⚖️",
    layout="centered"
)

# --- Sidebar ---
with st.sidebar:
    st.title("⚖️ Guidance Center")
    st.markdown("""
    This assistant helps you understand **Indian Government Rules** and **Penalties (2026)**.
    
    **How to use:**
    1. Describe your situation or grievance.
    2. The AI will search the official rules.
    3. It will provide the relevant section and punishment.
    
    *Note: This is an AI tool for information only. Consult a legal expert for official matters.*
    """)
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

# --- Title ---
st.title("AI-Powered Grievance Assistant")
st.caption("Powered by Groq Llama 3.3 & LangChain RAG")

# --- Initialize Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []

if "assistant" not in st.session_state:
    with st.spinner("Initializing Assistant..."):
        st.session_state.assistant = get_grievance_assistant()

# --- Display Chat History ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Chat Input ---
if prompt := st.chat_input("Describe your grievance (e.g., 'My neighbor is using a loudspeaker at midnight')"):
    
    # 1. Display User Message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Generate Assistant Response
    with st.chat_message("assistant"):
        with st.spinner("Searching official rules..."):
            try:
                # Invoke the assistant from your src/assistant.py
                response = st.session_state.assistant.invoke({"query": prompt})
                answer = response["result"]
                
                # Optionally display sources if you want to be extra professional
                st.markdown(answer)
                
                # Append to history
                st.session_state.messages.append({"role": "assistant", "content": answer})
                
            except Exception as e:
                st.error(f"An error occurred: {e}")