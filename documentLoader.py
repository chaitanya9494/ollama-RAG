"""
Document loader - Reads various file formats from documents folder
"""

import os
from typing import List, Dict
from pathlib import Path
import markdown
from pypdf import PdfReader
from docx import Document as DocxDocument

class DocumentLoader:
    """Load documents from various file formats"""
    
    def __init__(self, documents_path: str):
        self.documents_path = documents_path
        self.supported_extensions = {
            '.txt': self._load_txt,
            '.md': self._load_markdown,
            '.pdf': self._load_pdf,
            '.docx': self._load_docx
        }
    
    def load_documents(self) -> List[Dict[str, str]]:
        """
        Load all supported documents from the documents folder
        
        Returns:
            List of dicts with 'content', 'metadata' keys
        """
        documents = []
        
        if not os.path.exists(self.documents_path):
            print(f"⚠ Documents folder not found: {self.documents_path}")
            return documents
        
        print(f"Loading documents from: {self.documents_path}")
        print("-" * 60)
        
        # Walk through all files in documents folder
        for root, dirs, files in os.walk(self.documents_path):
            for filename in files:
                file_path = os.path.join(root, filename)
                extension = Path(filename).suffix.lower()
                
                if extension in self.supported_extensions:
                    try:
                        print(f"Loading: {filename}...", end=" ")
                        content = self.supported_extensions[extension](file_path)
                        
                        if content.strip():  # Only add non-empty documents
                            documents.append({
                                'content': content,
                                'metadata': {
                                    'source': filename,
                                    'file_path': file_path,
                                    'file_type': extension
                                }
                            })
                            print(f"✓ ({len(content)} chars)")
                        else:
                            print("✗ (empty)")
                            
                    except Exception as e:
                        print(f"✗ Error: {e}")
                else:
                    print(f"Skipping: {filename} (unsupported format)")
        
        print("-" * 60)
        print(f"✓ Loaded {len(documents)} documents")
        return documents
    
    def _load_txt(self, file_path: str) -> str:
        """Load plain text file"""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    
    def _load_markdown(self, file_path: str) -> str:
        """Load markdown file and convert to plain text"""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            md_content = f.read()
        
        # Convert markdown to HTML, then extract text
        html = markdown.markdown(md_content)
        
        # Simple HTML tag removal (good enough for our purpose)
        import re
        text = re.sub('<[^<]+?>', '', html)
        
        return text
    
    def _load_pdf(self, file_path: str) -> str:
        """Load PDF file"""
        try:
            reader = PdfReader(file_path)
            text = []
            
            for page in reader.pages:
                text.append(page.extract_text())
            
            return '\n\n'.join(text)
        except Exception as e:
            raise Exception(f"Error reading PDF: {e}")
    
    def _load_docx(self, file_path: str) -> str:
        """Load DOCX file"""
        try:
            doc = DocxDocument(file_path)
            text = []
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text.append(paragraph.text)
            
            return '\n\n'.join(text)
        except Exception as e:
            raise Exception(f"Error reading DOCX: {e}")
    
    def get_document_stats(self, documents: List[Dict]) -> Dict:
        """Get statistics about loaded documents"""
        if not documents:
            return {"total_documents": 0}
        
        total_chars = sum(len(doc['content']) for doc in documents)
        total_words = sum(len(doc['content'].split()) for doc in documents)
        
        file_types = {}
        for doc in documents:
            file_type = doc['metadata']['file_type']
            file_types[file_type] = file_types.get(file_type, 0) + 1
        
        return {
            "total_documents": len(documents),
            "total_characters": total_chars,
            "total_words": total_words,
            "avg_chars_per_doc": total_chars // len(documents),
            "file_types": file_types
        }