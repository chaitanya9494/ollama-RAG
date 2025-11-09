"""
Embedding generator - Create vector embeddings for text chunks
"""

from typing import List, Dict
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

class EmbeddingGenerator:
    """Generate embeddings using sentence-transformers"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedding model
        
        Args:
            model_name: Name of the sentence-transformer model
        """
        print(f"Loading embedding model: {model_name}...")
        self.model_name = model_name  # Store the name
        self.model = SentenceTransformer(model_name)
        self.embedding_dimension = self.model.get_sentence_embedding_dimension()
        print(f"✓ Model loaded (dimension: {self.embedding_dimension})")
    
    def generate_embeddings(self, chunks: List[Dict[str, str]], batch_size: int = 32) -> List[Dict]:
        """
        Generate embeddings for all chunks
        
        Args:
            chunks: List of chunk dicts with 'content' key
            batch_size: Number of chunks to process at once
        
        Returns:
            List of chunks with added 'embedding' key
        """
        print(f"\nGenerating embeddings for {len(chunks)} chunks...")
        print(f"Batch size: {batch_size}")
        print("-" * 60)
        
        # Extract texts
        texts = [chunk['content'] for chunk in chunks]
        
        # Generate embeddings with progress bar
        embeddings = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Processing batches"):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.model.encode(
                batch_texts,
                show_progress_bar=False,
                convert_to_numpy=True
            )
            embeddings.extend(batch_embeddings)
        
        # Add embeddings to chunks
        chunks_with_embeddings = []
        for chunk, embedding in zip(chunks, embeddings):
            chunk_with_emb = chunk.copy()
            chunk_with_emb['embedding'] = embedding
            chunks_with_embeddings.append(chunk_with_emb)
        
        print("-" * 60)
        print(f"✓ Generated {len(embeddings)} embeddings")
        print(f"  Embedding dimension: {self.embedding_dimension}")
        
        return chunks_with_embeddings
    
    def generate_query_embedding(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query
        
        Args:
            query: Query text
        
        Returns:
            Numpy array of embedding
        """
        return self.model.encode(query, convert_to_numpy=True)
    
    def get_model_info(self) -> Dict:
        """Get information about the embedding model"""
        return {
            "model_name": self.model_name,  # Use stored name
            "embedding_dimension": self.embedding_dimension,
            "max_sequence_length": self.model.max_seq_length
        }