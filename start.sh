#!/bin/bash
# Wait for Ollama to be ready
until curl -s http://ollama:11434/api/tags >/dev/null; do
    echo "Waiting for Ollama to be ready..."
    sleep 5
done

# Pull the model if not already present
echo "Checking for Qwen3 model..."
MODEL_EXISTS=$(curl -s http://ollama:11434/api/tags | grep -c "qwen3:4b-instruct-2507-q4_K_M" || true)

if [ "$MODEL_EXISTS" -eq 0 ]; then
    echo "Pulling Qwen3 model..."
    curl -X POST http://ollama:11434/api/pull -d '{"name": "qwen3:4b-instruct-2507-q4_K_M"}'
else
    echo "Qwen3 model already exists"
fi

# Also pull the embedding model
echo "Checking for embedding model..."
EMBED_MODEL_EXISTS=$(curl -s http://ollama:11434/api/tags | grep -c "nomic-embed-text" || true)

if [ "$EMBED_MODEL_EXISTS" -eq 0 ]; then
    echo "Pulling nomic-embed-text model..."
    curl -X POST http://ollama:11434/api/pull -d '{"name": "nomic-embed-text"}'
else
    echo "nomic-embed-text model already exists"
fi

# Start the Streamlit app
streamlit run main.py --server.port=8501 --server.address=0.0.0.0