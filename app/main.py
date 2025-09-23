import streamlit as st
import ollama
import os
import requests
import uuid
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

# Initialize chat session
if 'current_chat_id' not in st.session_state:
    st.session_state.current_chat_id = str(uuid.uuid4())

if 'chat_history_manager' not in st.session_state:
    st.session_state.chat_history_manager = ChatHistory(st.session_state.current_chat_id)

# Streamlit UI
st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")

# Sidebar for chat management
with st.sidebar:
    st.header("Chat Management")
    
    # New chat button
    if st.button("➕ New Chat"):
        st.session_state.current_chat_id = str(uuid.uuid4())
        st.session_state.chat_history_manager = ChatHistory(st.session_state.current_chat_id)
        st.rerun()
    
    # List existing chats
    st.subheader("Recent Chats")
    chats = ChatHistory.list_chats()
    
    # Sort chats by most recent (based on file modification time)
    chat_files = []
    for chat in chats:
        chat_file = f"/app/chat_history/chat_{chat['id']}.json"
        if os.path.exists(chat_file):
            chat_files.append((chat, os.path.getmtime(chat_file)))
    
    chat_files.sort(key=lambda x: x[1], reverse=True)
    sorted_chats = [chat[0] for chat in chat_files]
    
    for chat in sorted_chats[:10]:  # Show last 10 chats
        col1, col2 = st.columns([4, 1])
        with col1:
            # Use unique keys that won't conflict with session state
            if st.button(f"💬 {chat['title']}", key=f"switch_chat_{chat['id']}"):
                st.session_state.current_chat_id = chat['id']
                st.session_state.chat_history_manager = ChatHistory(st.session_state.current_chat_id)
                st.rerun()
        with col2:
            # Use unique keys for delete buttons
            if st.button("🗑️", key=f"delete_chat_{chat['id']}"):
                ChatHistory.delete_chat(chat['id'])
                if st.session_state.current_chat_id == chat['id']:
                    # If we're deleting the current chat, switch to a new one
                    st.session_state.current_chat_id = str(uuid.uuid4())
                    st.session_state.chat_history_manager = ChatHistory(st.session_state.current_chat_id)
                st.rerun()
    
    st.divider()
    
    # Document management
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
    
    # Clear current chat
    if st.button("Clear Current Chat"):
        st.session_state.chat_history_manager.clear_history()
        st.success("Current chat cleared!")
        st.rerun()

# Main chat interface
st.title("🤖 RAG Chatbot")
st.caption("Powered by Qwen3 4B Instruct model with 128k context | FAISS RAG")

# Display current chat title
current_chat = next((chat for chat in ChatHistory.list_chats() if chat["id"] == st.session_state.current_chat_id), None)
if current_chat:
    st.subheader(f"Current Chat: {current_chat['title']}")

# Display chat history
for message in st.session_state.chat_history_manager.get_history():
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # Only show sources if they exist and are not empty
        if "sources" in message and message["sources"] and any(source != "Unknown" for source in message["sources"]):
            with st.expander("Sources"):
                for source in message["sources"]:
                    if source != "Unknown":  # Only show actual document sources
                        st.markdown(f"- {source}")

# Chat input
if prompt := st.chat_input("Ask something..."):
    # Add user message to history
    st.session_state.chat_history_manager.add_message("user", prompt)
    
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
    
    # Generate response using Qwen3 with optimized parameters
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # Stream response from Qwen3 model
        try:
            stream = ollama.chat(
                model="qwen3:4b-instruct-2507-q4_K_M",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                stream=True,
                options={
                    "num_ctx": 131072,
                    "temperature": 0.3,
                    "repeat_penalty": 1.1
                }
            )
            
            for chunk in stream:
                full_response += chunk['message']['content']
                message_placeholder.markdown(full_response + "▌")
            
            message_placeholder.markdown(full_response)
            
            # Show sources only if there are actual document sources (not "Unknown")
            if sources and any(source != "Unknown" and source != "system" for source in sources):
                with st.expander("Sources"):
                    for source in sources:
                        if source != "Unknown" and source != "system":  # Only show actual document sources
                            st.markdown(f"- {source}")
        except Exception as e:
            st.error(f"Error generating response: {str(e)}")
            full_response = "Sorry, I encountered an error while generating the response."
            message_placeholder.markdown(full_response)

    # And in the message saving part:
    # Add assistant response to history with sources (only if there are actual sources)
    actual_sources = [source for source in sources if source != "Unknown" and source != "system"] if sources else None
    st.session_state.chat_history_manager.add_message("assistant", full_response, actual_sources)