import os
import hashlib
import json
import traceback
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.docstore.document import Document

class RAGPipeline:
    def __init__(self, data_path="./data"):
        self.data_path = data_path
        # Create data directory if it doesn't exist
        os.makedirs(self.data_path, exist_ok=True)
        
        # Configure Ollama connection with larger context
        ollama_host = os.environ.get('OLLAMA_HOST', 'http://ollama:11434')
        self.embeddings = OllamaEmbeddings(
            model="nomic-embed-text",
            base_url=ollama_host
        )
        
        # Increase chunk size for larger context window
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,  # Increased from 1000
            chunk_overlap=400   # Increased from 200
        )
        self.vectorstore = None
        self.doc_metadata = {}  # Store document metadata
        self.metadata_file = "doc_metadata.json"
        self.load_metadata()
        self.load_documents()

    def load_metadata(self):
        """Load document metadata from file"""
        if os.path.exists(self.metadata_file):
            with open(self.metadata_file, 'r') as f:
                self.doc_metadata = json.load(f)

    def save_metadata(self):
        """Save document metadata to file"""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.doc_metadata, f)

    def get_file_hash(self, file_path):
        """Generate hash for file content"""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def load_documents(self):
        """Load documents from data directory"""
        documents = []
        updated = False
        
        # Ensure data directory exists
        os.makedirs(self.data_path, exist_ok=True)
        
        for file in os.listdir(self.data_path):
            file_path = os.path.join(self.data_path, file)
            if not os.path.isfile(file_path):
                continue
                
            try:
                # Check if file has been processed before
                file_hash = self.get_file_hash(file_path)
                if file_hash in self.doc_metadata and os.path.exists("faiss_index"):
                    continue  # Skip if already processed
                
                # Process new or modified file
                if file.endswith(".pdf"):
                    loader = PyPDFLoader(file_path)
                elif file.endswith(".txt"):
                    loader = TextLoader(file_path)
                else:
                    continue
                    
                docs = loader.load()
                for doc in docs:
                    doc.metadata['source'] = file
                    doc.metadata['file_hash'] = file_hash
                documents.extend(docs)
                
                # Update metadata
                self.doc_metadata[file_hash] = {
                    'filename': file,
                    'path': file_path
                }
                updated = True
                
            except Exception as e:
                print(f"Error loading {file}: {e}")
                traceback.print_exc()
        
        # Save metadata if updated
        if updated:
            self.save_metadata()
        
        # Create or update vectorstore
        if documents:
            split_docs = self.text_splitter.split_documents(documents)
            if os.path.exists("faiss_index") and not updated:
                # Load existing index
                self.vectorstore = FAISS.load_local("faiss_index", self.embeddings, allow_dangerous_deserialization=True)
                self.vectorstore.add_documents(split_docs)
            else:
                # Create new index
                self.vectorstore = FAISS.from_documents(split_docs, self.embeddings)
            
            # Save index
            self.vectorstore.save_local("faiss_index")
        elif os.path.exists("faiss_index"):
            # Load existing index if no new documents
            self.vectorstore = FAISS.load_local("faiss_index", self.embeddings, allow_dangerous_deserialization=True)

    def add_document(self, file_path):
        """Add a new document to the vectorstore"""
        try:
            print(f"Adding document: {file_path}")
            
            # Check if file exists
            if not os.path.exists(file_path):
                print(f"File does not exist: {file_path}")
                return False
            
            # Check file permissions
            if not os.access(file_path, os.R_OK):
                print(f"No read permission for file: {file_path}")
                return False
            
            # Process document based on file type
            if file_path.endswith(".pdf"):
                loader = PyPDFLoader(file_path)
            elif file_path.endswith(".txt"):
                loader = TextLoader(file_path)
            else:
                print(f"Unsupported file type: {file_path}")
                return False
            
            # Load documents
            docs = loader.load()
            print(f"Loaded {len(docs)} documents from {file_path}")
            
            if not docs:
                print("No content found in document")
                return False
            
            filename = os.path.basename(file_path)
            file_hash = self.get_file_hash(file_path)
            
            # Add metadata
            for doc in docs:
                doc.metadata['source'] = filename
                doc.metadata['file_hash'] = file_hash
            
            # Split and add to vectorstore
            split_docs = self.text_splitter.split_documents(docs)
            print(f"Split into {len(split_docs)} chunks")
            
            if self.vectorstore:
                self.vectorstore.add_documents(split_docs)
            else:
                self.vectorstore = FAISS.from_documents(split_docs, self.embeddings)
            
            # Update metadata
            self.doc_metadata[file_hash] = {
                'filename': filename,
                'path': file_path
            }
            self.save_metadata()
            self.vectorstore.save_local("faiss_index")
            
            print(f"Successfully added document: {filename}")
            return True
        except Exception as e:
            print(f"Error adding document {file_path}: {e}")
            traceback.print_exc()
            return False

    def get_context_with_sources(self, query, k=6):  # Increased from 4
        """Get context with source information"""
        if not self.vectorstore:
            return "", []
        
        # Perform similarity search with scores
        docs_and_scores = self.vectorstore.similarity_search_with_score(query, k=k)
        
        # Extract documents and sources
        docs = [doc for doc, score in docs_and_scores]
        sources = list(set([doc.metadata.get('source', 'Unknown') for doc in docs]))
        
        # Combine context
        context = "\n".join([doc.page_content for doc in docs])
        
        return context, sources