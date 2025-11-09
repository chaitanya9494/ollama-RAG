"""
FAISS Vector Store - Store and retrieve document embeddings
"""

import os
import pickle
import numpy as np
import faiss
from typing import List, Dict, Tuple

class FAISSVectorStore:
    """Vector store using FAISS for similarity search"""
    
    def __init__(self, dimension: int, index_path: str = "./data/faiss_index"):
        """
        Initialize FAISS vector store
        
        Args:
            dimension: Dimension of embeddings
            index_path: Path to save/load index
        """
        self.dimension = dimension
        self.index_path = index_path
        self.metadata_path = index_path + "_metadata.pkl"
        
        # Create FAISS index (using L2 distance)
        self.index = faiss.IndexFlatL2(dimension)
        
        # Store metadata separately (FAISS only stores vectors)
        self.metadata = []
        
        print(f"✓ FAISS index initialized (dimension: {dimension})")
    
    def add_documents(self, chunks_with_embeddings: List[Dict]):
        """
        Add documents to the vector store
        
        Args:
            chunks_with_embeddings: List of chunks with 'embedding' and 'metadata'
        """
        print(f"\nAdding {len(chunks_with_embeddings)} documents to vector store...")
        print("-" * 60)
        
        # Extract embeddings and metadata
        embeddings = []
        for chunk in chunks_with_embeddings:
            embeddings.append(chunk['embedding'])
            
            # Store everything except embedding in metadata
            metadata = {
                'content': chunk['content'],
                'metadata': chunk['metadata']
            }
            self.metadata.append(metadata)
        
        # Convert to numpy array
        embeddings_array = np.array(embeddings).astype('float32')
        
        print(f"Embeddings shape: {embeddings_array.shape}")
        
        # Add to FAISS index
        self.index.add(embeddings_array)
        
        print(f"✓ Added {self.index.ntotal} vectors to index")
        print("-" * 60)
    
    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> List[Dict]:
        """
        Search for similar documents
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
        
        Returns:
            List of dicts with 'content', 'metadata', 'score'
        """
        if self.index.ntotal == 0:
            print("⚠ Index is empty!")
            return []
        
        # Ensure query is 2D array
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        query_embedding = query_embedding.astype('float32')
        
        # Search
        distances, indices = self.index.search(query_embedding, top_k)
        
        # Prepare results
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.metadata):  # Valid index
                result = {
                    'content': self.metadata[idx]['content'],
                    'metadata': self.metadata[idx]['metadata'],
                    'distance': float(distance),
                    'similarity_score': self._distance_to_similarity(distance)
                }
                results.append(result)
        
        return results
    
    def _distance_to_similarity(self, distance: float) -> float:
        """
        Convert L2 distance to similarity score (0-1)
        Closer to 1 means more similar
        """
        # Using exponential decay: similarity = e^(-distance)
        return np.exp(-distance / 10)  # Divide by 10 to scale
    
    def save(self):
        """Save index and metadata to disk"""
        print(f"\nSaving vector store...")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, self.index_path)
        
        # Save metadata
        with open(self.metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        
        print(f"✓ Saved index to: {self.index_path}")
        print(f"✓ Saved metadata to: {self.metadata_path}")
    
    def load(self):
        """Load index and metadata from disk"""
        if not os.path.exists(self.index_path):
            print(f"⚠ Index file not found: {self.index_path}")
            return False
        
        if not os.path.exists(self.metadata_path):
            print(f"⚠ Metadata file not found: {self.metadata_path}")
            return False
        
        print(f"\nLoading vector store...")
        
        # Load FAISS index
        self.index = faiss.read_index(self.index_path)
        
        # Load metadata
        with open(self.metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)
        
        print(f"✓ Loaded {self.index.ntotal} vectors from index")
        print(f"✓ Loaded {len(self.metadata)} metadata entries")
        
        return True
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store"""
        return {
            "total_vectors": self.index.ntotal,
            "dimension": self.dimension,
            "total_metadata": len(self.metadata),
            "index_path": self.index_path
        }
