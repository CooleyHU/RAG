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
    def __init__(self, data_path="./data", index_path="/app/faiss_index"):
        self.data_path = data_path
        self.index_path = index_path
        # Create data directory if it doesn't exist
        os.makedirs(self.data_path, exist_ok=True)
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        # Configure Ollama connection
        ollama_host = os.environ.get('OLLAMA_HOST', 'http://ollama:11434')
        self.embeddings = OllamaEmbeddings(
            model="nomic-embed-text",
            base_url=ollama_host
        )
        
        # Increase chunk size for larger context window
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=400
        )
        self.vectorstore = None
        self.doc_metadata = {}
        self.metadata_file = "/app/chat_history/doc_metadata.json"
        os.makedirs(os.path.dirname(self.metadata_file), exist_ok=True)
        self.load_metadata()
        self.load_documents()

    def load_metadata(self):
        """Load document metadata from file"""
        if os.path.exists(self.metadata_file):
            try:
                with open(self.metadata_file, 'r') as f:
                    self.doc_metadata = json.load(f)
            except:
                self.doc_metadata = {}

    def save_metadata(self):
        """Save document metadata to file"""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(self.doc_metadata, f)
        except Exception as e:
            print(f"Error saving meta {e}")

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
        
        # Try to load existing vectorstore, handle missing/corrupted index gracefully
        if os.path.exists(self.index_path) and os.path.isdir(self.index_path):
            index_files_exist = (
                os.path.exists(os.path.join(self.index_path, "index.faiss")) and
                os.path.exists(os.path.join(self.index_path, "index.pkl"))
            )
            
            if index_files_exist:
                try:
                    self.vectorstore = FAISS.load_local(self.index_path, self.embeddings, allow_dangerous_deserialization=True)
                    print("Loaded existing FAISS index")
                except Exception as e:
                    print(f"Failed to load existing FAISS index, will recreate: {e}")
                    # Remove corrupted index
                    import shutil
                    try:
                        shutil.rmtree(self.index_path)
                        os.makedirs(self.index_path, exist_ok=True)
                    except:
                        pass  # Ignore errors during cleanup
            else:
                print("FAISS index files missing, will recreate")
                # Remove incomplete index directory
                import shutil
                try:
                    shutil.rmtree(self.index_path)
                    os.makedirs(self.index_path, exist_ok=True)
                except:
                    pass
        
        # Process documents
        for file in os.listdir(self.data_path):
            file_path = os.path.join(self.data_path, file)
            if not os.path.isfile(file_path):
                continue
                
            try:
                # Check if file has been processed before
                file_hash = self.get_file_hash(file_path)
                if file_hash in self.doc_metadata and self.vectorstore is not None:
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
            if self.vectorstore:
                self.vectorstore.add_documents(split_docs)
            else:
                self.vectorstore = FAISS.from_documents(split_docs, self.embeddings)
            
            # Save index
            self.vectorstore.save_local(self.index_path)
            print("Saved FAISS index")
        elif not self.vectorstore and os.path.exists(self.index_path):
            # Try to load existing index one more time
            try:
                self.vectorstore = FAISS.load_local(self.index_path, self.embeddings, allow_dangerous_deserialization=True)
                print("Loaded existing FAISS index on second attempt")
            except:
                # Create empty index if nothing exists
                dummy_doc = Document(page_content="Initial document", metadata={"source": "system"})
                self.vectorstore = FAISS.from_documents([dummy_doc], self.embeddings)
                self.vectorstore.save_local(self.index_path)
                print("Created new empty FAISS index")
        elif not self.vectorstore:
            # Create empty index if no documents and no existing index
            dummy_doc = Document(page_content="Initial document", metadata={"source": "system"})
            self.vectorstore = FAISS.from_documents([dummy_doc], self.embeddings)
            self.vectorstore.save_local(self.index_path)
            print("Created new empty FAISS index")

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
            self.vectorstore.save_local(self.index_path)
            
            print(f"Successfully added document: {filename}")
            return True
        except Exception as e:
            print(f"Error adding document {file_path}: {e}")
            traceback.print_exc()
            return False

    def get_context_with_sources(self, query, k=6):
        """Get context with source information"""
        if not self.vectorstore:
            return "", []
        
        try:
            # Perform similarity search with scores
            docs_and_scores = self.vectorstore.similarity_search_with_score(query, k=k)
            
            # Extract documents and sources
            docs = [doc for doc, score in docs_and_scores]
            # Filter out system/dummy documents
            valid_docs = [doc for doc in docs if doc.metadata.get('source') != 'system']
            sources = list(set([doc.metadata.get('source', 'Unknown') for doc in valid_docs]))
            
            # Combine context only from valid documents
            context = "\n".join([doc.page_content for doc in valid_docs])
            
            # Only return sources if we actually found relevant documents (excluding system)
            if context.strip() and sources and any(source != "Unknown" and source != "system" for source in sources):
                actual_sources = [source for source in sources if source != "Unknown" and source != "system"]
                return context, actual_sources
            else:
                return context, []  # Return empty sources if no actual documents found
        except Exception as e:
            print(f"Error in similarity search: {e}")
            return "", []