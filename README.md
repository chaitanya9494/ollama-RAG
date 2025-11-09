# Ollama RAG

A local Retrieval-Augmented Generation (RAG) system using Ollama for document-based question answering.

## Features

- Multi-format document support (PDF, DOCX, Markdown, Text)
- Semantic search with FAISS vector database
- Local LLM integration via Ollama
- Interactive CLI chatbot
- Privacy-first: all processing happens locally

## Prerequisites

- Python 3.9+
- [Ollama](https://ollama.ai) installed and running
- At least 8GB RAM (16GB recommended)

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Setup Ollama

```bash
# Start Ollama
ollama serve

# Pull a model (in another terminal)
ollama pull gemma2:2b
```

### 3. Add Documents

Place your documents in the `documents/` folder:
- Supported formats: PDF, DOCX, MD, TXT

### 4. Run Chatbot

```bash
python chatbot.py
```

The system will automatically:
1. Load and chunk your documents
2. Generate embeddings
3. Build FAISS index
4. Start interactive chat

## Usage

### Interactive Chat

```bash
python chatbot.py
```

Commands:
- `quit` or `exit`: Exit chatbot
- `sources`: Toggle source citations
- `context`: Toggle context display

### Programmatic Usage

```python
from rag_pipeline import RAGPipeline

# Initialize
pipeline = RAGPipeline()

# Query
result = pipeline.query("What is the company policy?")
print(result['answer'])
print(result['sources'])
```

## Configuration

Edit `config.py` to customize:

```python
CHUNK_SIZE = 500              # Characters per chunk
CHUNK_OVERLAP = 50            # Overlap between chunks
TOP_K_RESULTS = 3             # Number of chunks to retrieve
SIMILARITY_THRESHOLD = 0.3    # Minimum similarity score
DEFAULT_MODEL = "gemma2:2b"   # Ollama model
```

## Architecture

```
┌─────────────┐
│  Documents  │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Chunking   │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│ Embeddings  │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│    FAISS    │
│   Index     │
└──────┬──────┘
       │
       ▼
┌─────────────┐      ┌─────────────┐
│   Query     │─────▶│  Retrieval  │
└─────────────┘      └──────┬──────┘
                            │
                            ▼
                     ┌─────────────┐
                     │   Ollama    │
                     │     LLM     │
                     └──────┬──────┘
                            │
                            ▼
                     ┌─────────────┐
                     │   Answer    │
                     └─────────────┘
```

## Project Structure

```
ollama-RAG/
├── config.py              # Configuration
├── documentLoader.py      # Document loading
├── textChunker.py        # Text chunking
├── embeddingGenerator.py # Embedding generation
├── rag_pipeline.py       # Main RAG logic
├── chatbot.py           # CLI interface
├── src/
│   ├── retrieval/
│   │   ├── faiss_store.py   # FAISS vector store
│   │   └── retriever.py     # Retrieval logic
│   └── llm/
│       └── ollama_client.py # Ollama integration
├── documents/           # Your documents
├── data/               # Generated indices
└── requirements.txt    # Dependencies
```

## How It Works

1. **Document Loading**: Extracts text from various file formats
2. **Chunking**: Splits documents into manageable pieces (500 chars)
3. **Embedding**: Converts chunks to 384-dimensional vectors
4. **Indexing**: Stores vectors in FAISS for fast similarity search
5. **Retrieval**: Finds most relevant chunks for user query
6. **Generation**: LLM generates answer based on retrieved context

## Models

### Recommended Ollama Models

- **gemma2:2b** (2GB) - Fast, good for testing
- **llama2:7b** (7GB) - Better quality, production-ready
- **mistral:7b** (7GB) - Great balance of speed and quality

Change model in `config.py`:
```python
DEFAULT_MODEL = "llama2:7b"
```

## Performance

On average hardware (Intel i5, 16GB RAM):
- **Indexing**: ~100 documents/minute
- **Query**: ~2-3 seconds end-to-end
- **Memory**: ~2-4GB with gemma2:2b

## Troubleshooting

### "Ollama connection failed"
```bash
# Ensure Ollama is running
ollama serve
```

### "Model not found"
```bash
# Pull the model first
ollama pull gemma2:2b
```

### Slow performance
- Use smaller chunk size (300-400)
- Reduce top_k to 2
- Use faster model (gemma2:2b)
- Add GPU support for embeddings

## Contributing

Contributions welcome! Please feel free to submit issues or pull requests.

## License

MIT License - feel free to use this project however you like.

## Acknowledgments

- [Ollama](https://ollama.ai) - Local LLM runtime
- [FAISS](https://github.com/facebookresearch/faiss) - Vector similarity search
- [sentence-transformers](https://www.sbert.net/) - Embedding models
