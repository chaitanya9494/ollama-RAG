# Ollama settings
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "gemma2:2b"  # Start with smaller model for testing
ALTERNATIVE_MODEL = "deepseek-r1:8b"

# Embedding model settings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Fast and efficient
EMBEDDING_DIMENSION = 384  # Dimension for this model

# Document processing settings
CHUNK_SIZE = 500  # Characters per chunk
CHUNK_OVERLAP = 50  # Overlap between chunks
SUPPORTED_EXTENSIONS = [".txt", ".md", ".pdf", ".docx"]

# Vector database settings
FAISS_INDEX_PATH = "./data/faiss_index/index.faiss"
COLLECTION_NAME = "rag_documents"

# Retrieval settings
TOP_K_RESULTS = 3  # Number of chunks to retrieve
SIMILARITY_THRESHOLD = 0.3  # Minimum similarity score (0-1), higher = more strict

# LLM settings
MAX_TOKENS = 1024
TEMPERATURE = 0.7
SYSTEM_PROMPT = """You are a helpful AI assistant. Answer questions based on the provided context.
If you cannot find the answer in the context, say "I don't have enough information to answer that."
Always be concise and accurate."""

# Paths
DOCUMENTS_PATH = "./documents"
DATA_PATH = "./data"