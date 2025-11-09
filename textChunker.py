"""
Text chunker - Split documents into smaller chunks for embedding
"""

from typing import List, Dict
import re

class TextChunker:
    """Split text into chunks with overlap"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Initialize chunker
        
        Args:
            chunk_size: Maximum characters per chunk
            chunk_overlap: Characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_documents(self, documents: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """
        Chunk all documents
        
        Args:
            documents: List of document dicts with 'content' and 'metadata'
        
        Returns:
            List of chunk dicts with 'content', 'metadata', 'chunk_id'
        """
        all_chunks = []
        
        print(f"\nChunking documents...")
        print(f"Chunk size: {self.chunk_size} chars, Overlap: {self.chunk_overlap} chars")
        print("-" * 60)
        
        for doc_idx, document in enumerate(documents):
            content = document['content']
            metadata = document['metadata']
            
            # Split into chunks
            chunks = self._split_text(content)
            
            print(f"Document: {metadata['source']}")
            print(f"  Created {len(chunks)} chunks")
            
            # Create chunk objects with metadata
            for chunk_idx, chunk_text in enumerate(chunks):
                chunk = {
                    'content': chunk_text,
                    'metadata': {
                        **metadata,  # Copy original metadata
                        'chunk_id': f"{doc_idx}_{chunk_idx}",
                        'chunk_index': chunk_idx,
                        'total_chunks': len(chunks)
                    }
                }
                all_chunks.append(chunk)
        
        print("-" * 60)
        print(f"✓ Created {len(all_chunks)} total chunks from {len(documents)} documents")
        
        return all_chunks
    
    def _split_text(self, text: str) -> List[str]:
        """
        Split text into chunks with overlap
        
        Strategy:
        1. Try to split on paragraph boundaries
        2. If paragraphs too large, split on sentences
        3. If sentences too large, split on words
        """
        # Clean up text
        text = self._clean_text(text)
        
        if len(text) <= self.chunk_size:
            return [text]
        
        chunks = []
        
        # Try splitting by paragraphs first
        paragraphs = text.split('\n\n')
        current_chunk = ""
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # If adding this paragraph exceeds chunk size
            if len(current_chunk) + len(paragraph) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    # Start new chunk with overlap
                    overlap_text = current_chunk[-self.chunk_overlap:] if len(current_chunk) > self.chunk_overlap else current_chunk
                    current_chunk = overlap_text + " " + paragraph
                else:
                    # Paragraph itself is too large, split by sentences
                    sentence_chunks = self._split_by_sentences(paragraph)
                    chunks.extend(sentence_chunks[:-1])
                    current_chunk = sentence_chunks[-1] if sentence_chunks else ""
            else:
                current_chunk += (" " if current_chunk else "") + paragraph
        
        # Add the last chunk
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _split_by_sentences(self, text: str) -> List[str]:
        """Split text by sentences when paragraphs are too large"""
        # Simple sentence splitter
        sentences = re.split(r'[.!?]+\s+', text)
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            if len(current_chunk) + len(sentence) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    overlap_text = current_chunk[-self.chunk_overlap:]
                    current_chunk = overlap_text + " " + sentence
                else:
                    # Sentence too large, split by words
                    chunks.append(sentence[:self.chunk_size])
                    current_chunk = sentence[self.chunk_size-self.chunk_overlap:]
            else:
                current_chunk += (" " if current_chunk else "") + sentence
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """Clean up text - remove extra whitespace"""
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        # Replace multiple newlines with double newline
        text = re.sub(r'\n\n+', '\n\n', text)
        return text.strip()
    
    def get_chunk_stats(self, chunks: List[Dict]) -> Dict:
        """Get statistics about chunks"""
        if not chunks:
            return {"total_chunks": 0}
        
        chunk_sizes = [len(chunk['content']) for chunk in chunks]
        
        return {
            "total_chunks": len(chunks),
            "min_chunk_size": min(chunk_sizes),
            "max_chunk_size": max(chunk_sizes),
            "avg_chunk_size": sum(chunk_sizes) // len(chunks),
            "total_characters": sum(chunk_sizes)
        }