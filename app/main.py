import streamlit as st
import ollama
import os
import requests
from rag import RAGPipeline
from chat_history import ChatHistory

# Check Ollama connection
def check_ollama_connection():
    try:
        ollama_host = os.environ.get('OLLAMA_HOST', 'http://ollama:11434')
        response = requests.get(f"{ollama_host}/api/tags", timeout=5)
        return response.status_code == 200
    except:
        return False

# Initialize components
if 'rag' not in st.session_state:
    if not check_ollama_connection():
        st.error("Cannot connect to Ollama service. Please ensure Ollama is running.")
        st.stop()
    st.session_state.rag = RAGPipeline()
    
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = ChatHistory()

# Streamlit UI
st.set_page_config(page_title="Qwen3 RAG Chatbot", page_icon="🤖")
st.title("🤖 Qwen3 RAG Chatbot")
st.caption("Powered by Qwen3 4B Instruct model with 256k context | FAISS RAG")

# Sidebar for document upload
with st.sidebar:
    st.header("Document Management")
    uploaded_file = st.file_uploader("Upload a document", type=["pdf", "txt"])
    if uploaded_file:
        # Save uploaded file to data directory
        file_path = os.path.join("./data", uploaded_file.name)
        try:
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.success(f"Saved {uploaded_file.name} to {file_path}")
            
            # Add document to RAG pipeline
            success = st.session_state.rag.add_document(file_path)
            if success:
                st.success(f"Added {uploaded_file.name} to knowledge base!")
            else:
                st.error(f"Failed to add {uploaded_file.name} to knowledge base. Check logs for details.")
        except Exception as e:
            st.error(f"Error saving file: {str(e)}")

    st.divider()
    if st.button("Clear Chat History"):
        st.session_state.chat_history.clear_history()
        st.success("Chat history cleared!")

# Display chat history
for message in st.session_state.chat_history.get_history():
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(f"- {source}")

# Chat input
if prompt := st.chat_input("Ask something..."):
    # Add user message to history
    st.session_state.chat_history.add_message("user", prompt)
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get context and sources from RAG
    context, sources = st.session_state.rag.get_context_with_sources(prompt)
    
    # Prepare system prompt with context
    system_prompt = f"""
    You are a helpful AI assistant. Use the following context to answer the user's question.
    If you don't know the answer, say that you don't know.
    
    Context:
    {context}
    """
    
    # Generate response using Qwen3 with larger context
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # Stream response from Qwen3 model with context parameters
        try:
            stream = ollama.chat(
                model="qwen3:4b-instruct-2507-q4_K_M",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                stream=True,
                options={
                    "num_ctx": 32768,  # Set context window to 32K (adjust as needed)
                    "temperature": 0.7,
                    "repeat_penalty": 1.1
                }
            )
            
            for chunk in stream:
                full_response += chunk['message']['content']
                message_placeholder.markdown(full_response + "▌")
            
            message_placeholder.markdown(full_response)
            
            # Show sources
            if sources:
                with st.expander("Sources"):
                    for source in sources:
                        st.markdown(f"- {source}")
        except Exception as e:
            st.error(f"Error generating response: {str(e)}")
            full_response = "Sorry, I encountered an error while generating the response."
            message_placeholder.markdown(full_response)
    
    # Add assistant response to history with sources
    st.session_state.chat_history.add_message("assistant", full_response, sources)