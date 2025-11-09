"""
RAG Pipeline - Complete Retrieval-Augmented Generation system
"""

import os
from typing import Dict, List, Optional
from documentLoader import DocumentLoader
from textChunker import TextChunker
from embeddingGenerator import EmbeddingGenerator
from src.retrieval.faiss_store import FAISSVectorStore
from src.retrieval.retriever import Retriever
from src.llm.ollama_client import OllamaClient
import config

class RAGPipeline:
    """Complete RAG pipeline: Document loading -> Retrieval -> Generation"""
    
    def __init__(self, 
                 documents_path: str = None,
                 index_path: str = None,
                 model: str = None,
                 force_rebuild: bool = False):
        """
        Initialize RAG pipeline
        
        Args:
            documents_path: Path to documents folder
            index_path: Path to FAISS index
            model: Ollama model name
            force_rebuild: Whether to rebuild index even if it exists
        """
        self.documents_path = documents_path or config.DOCUMENTS_PATH
        self.index_path = index_path or config.FAISS_INDEX_PATH
        self.model = model or config.DEFAULT_MODEL
        
        # Initialize components
        self.embedding_gen = None
        self.vector_store = None
        self.retriever = None
        self.llm_client = None
        
        # Setup
        self._setup(force_rebuild)
    
    def _setup(self, force_rebuild: bool):
        """Setup all components"""
        print("=" * 60)
        print("INITIALIZING RAG PIPELINE")
        print("=" * 60)
        
        # 1. Initialize embedding generator
        print("\n[1/4] Loading embedding model...")
        self.embedding_gen = EmbeddingGenerator(config.EMBEDDING_MODEL)
        
        # 2. Initialize vector store
        print("\n[2/4] Setting up vector store...")
        self.vector_store = FAISSVectorStore(
            dimension=config.EMBEDDING_DIMENSION,
            index_path=self.index_path
        )
        
        # Try to load existing index
        index_exists = os.path.exists(self.index_path)
        
        if index_exists and not force_rebuild:
            print("Found existing index, loading...")
            if self.vector_store.load():
                print("✓ Loaded existing vector store")
            else:
                print("✗ Failed to load index, rebuilding...")
                self._build_index()
        else:
            if force_rebuild:
                print("Force rebuild enabled, creating new index...")
            else:
                print("No existing index found, building...")
            self._build_index()
        
        # 3. Initialize retriever
        print("\n[3/4] Setting up retriever...")
        self.retriever = Retriever(self.vector_store, self.embedding_gen)
        print("✓ Retriever ready")
        
        # 4. Initialize LLM client
        print("\n[4/4] Connecting to Ollama...")
        self.llm_client = OllamaClient(
            base_url=config.OLLAMA_BASE_URL,
            model=self.model
        )
        
        print("\n" + "=" * 60)
        print("✓ RAG PIPELINE READY!")
        print("=" * 60)
    
    def _build_index(self):
        """Build vector index from documents"""
        print("\nBuilding vector index from documents...")
        print("-" * 60)
        
        # Load documents
        loader = DocumentLoader(self.documents_path)
        documents = loader.load_documents()
        
        if not documents:
            print("✗ No documents found!")
            return
        
        # Chunk documents
        chunker = TextChunker(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        chunks = chunker.chunk_documents(documents)
        
        # Generate embeddings
        chunks_with_embeddings = self.embedding_gen.generate_embeddings(chunks)
        
        # Add to vector store
        self.vector_store.add_documents(chunks_with_embeddings)
        
        # Save index
        self.vector_store.save()
        
        print("-" * 60)
        print("✓ Index built successfully")
    
    def query(self, 
              question: str, 
              top_k: int = None,
              min_similarity: float = None,
              temperature: float = None,
              show_context: bool = False) -> Dict:
        """
        Ask a question and get an answer
        
        Args:
            question: User question
            top_k: Number of documents to retrieve
            min_similarity: Minimum similarity threshold
            temperature: LLM temperature
            show_context: Whether to include retrieved context in response
        
        Returns:
            Dict with 'answer', 'sources', 'context' (if show_context=True)
        """
        top_k = top_k or config.TOP_K_RESULTS
        min_similarity = min_similarity or config.SIMILARITY_THRESHOLD
        temperature = temperature or config.TEMPERATURE
        
        # 1. Retrieve relevant documents
        results = self.retriever.retrieve(
            question, 
            top_k=top_k, 
            min_similarity=min_similarity
        )
        
        if not results:
            return {
                "answer": "I couldn't find any relevant information in the documents to answer your question.",
                "sources": [],
                "context": ""
            }
        
        # 2. Format context
        context = self.retriever.format_context(results)
        
        # 3. Generate answer with LLM
        print("\nGenerating answer...")
        answer = self.llm_client.generate_with_context(
            query=question,
            context=context,
            system_prompt=config.SYSTEM_PROMPT,
            temperature=temperature,
            max_tokens=config.MAX_TOKENS
        )
        
        # 4. Extract sources
        sources = list(set([r['metadata']['source'] for r in results]))
        
        response = {
            "answer": answer,
            "sources": sources,
        }
        
        if show_context:
            response["context"] = context
        
        return response
    
    def chat(self):
        """Start interactive chat session"""
        print("\n" + "=" * 60)
        print("RAG CHATBOT - Interactive Mode")
        print("=" * 60)
        print("Ask questions about your documents!")
        print("Commands:")
        print("  'quit' or 'exit' - Exit the chatbot")
        print("  'sources' - Toggle showing sources")
        print("  'context' - Toggle showing retrieved context")
        print("=" * 60)
        
        show_sources = True
        show_context = False
        
        while True:
            print("\n" + "-" * 60)
            question = input("You: ").strip()
            
            if not question:
                continue
            
            if question.lower() in ['quit', 'exit']:
                print("Goodbye!")
                break
            
            if question.lower() == 'sources':
                show_sources = not show_sources
                print(f"Sources display: {'ON' if show_sources else 'OFF'}")
                continue
            
            if question.lower() == 'context':
                show_context = not show_context
                print(f"Context display: {'ON' if show_context else 'OFF'}")
                continue
            
            # Get answer
            response = self.query(question, show_context=show_context)
            
            print("\nAssistant:", response['answer'])
            
            if show_sources and response['sources']:
                print(f"\nSources: {', '.join(response['sources'])}")
            
            if show_context and 'context' in response:
                print(f"\n[Retrieved Context]")
                print("-" * 60)
                print(response['context'][:500] + "..." if len(response['context']) > 500 else response['context'])
    
    def get_stats(self) -> Dict:
        """Get pipeline statistics"""
        return {
            "vector_store": self.vector_store.get_stats(),
            "embedding_model": self.embedding_gen.get_model_info(),
            "llm_model": self.llm_client.get_model_info()
        }
