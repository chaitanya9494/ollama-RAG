"""
Retriever - Find relevant documents for a query
"""

from typing import List, Dict
import numpy as np
from .faiss_store import FAISSVectorStore

class Retriever:
    """Retrieve relevant documents based on query"""
    
    def __init__(self, vector_store: FAISSVectorStore, embedding_generator):
        """
        Initialize retriever
        
        Args:
            vector_store: FAISS vector store instance
            embedding_generator: Embedding generator for queries
        """
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
    
    def retrieve(self, query: str, top_k: int = 3, min_similarity: float = 0.0) -> List[Dict]:
        """
        Retrieve relevant documents for a query
        
        Args:
            query: User query
            top_k: Number of documents to retrieve
            min_similarity: Minimum similarity threshold (0-1)
        
        Returns:
            List of relevant chunks with content and metadata
        """
        print(f"\nRetrieving documents for query: '{query}'")
        print(f"Top K: {top_k}, Min similarity: {min_similarity}")
        print("-" * 60)
        
        # Generate query embedding
        query_embedding = self.embedding_generator.generate_query_embedding(query)
        
        # Search vector store
        results = self.vector_store.search(query_embedding, top_k=top_k)
        
        # Filter by similarity threshold
        filtered_results = [
            r for r in results 
            if r['similarity_score'] >= min_similarity
        ]
        
        print(f"✓ Found {len(filtered_results)} relevant documents")
        
        # Show results summary
        for idx, result in enumerate(filtered_results):
            print(f"\n  Result {idx + 1}:")
            print(f"    Source: {result['metadata']['source']}")
            print(f"    Similarity: {result['similarity_score']:.3f}")
            print(f"    Preview: {result['content'][:100]}...")
        
        print("-" * 60)
        
        return filtered_results
    
    def format_context(self, results: List[Dict]) -> str:
        """
        Format retrieved documents into context string for LLM
        
        Args:
            results: Retrieved documents
        
        Returns:
            Formatted context string
        """
        if not results:
            return "No relevant context found."
        
        context_parts = []
        for idx, result in enumerate(results):
            source = result['metadata']['source']
            content = result['content']
            
            context_parts.append(f"[Source {idx + 1}: {source}]\n{content}")
        
        return "\n\n---\n\n".join(context_parts)
