"""
Ollama LLM Client - Interface to local Ollama models
"""

import requests
import json
from typing import Dict, List, Optional

class OllamaClient:
    """Client for interacting with Ollama API"""
    
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "gemma2:2b"):
        """
        Initialize Ollama client
        
        Args:
            base_url: Ollama API base URL
            model: Name of the model to use
        """
        self.base_url = base_url
        self.model = model
        self.api_generate = f"{base_url}/api/generate"
        self.api_chat = f"{base_url}/api/chat"
        
        # Verify connection
        self._verify_connection()
    
    def _verify_connection(self):
        """Verify that Ollama is running and model is available"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m['name'] for m in models]
                
                if self.model in model_names:
                    print(f"✓ Connected to Ollama (model: {self.model})")
                else:
                    print(f"⚠ Model '{self.model}' not found. Available models: {model_names}")
                    if model_names:
                        self.model = model_names[0]
                        print(f"  Using '{self.model}' instead")
            else:
                print(f"⚠ Ollama connection issue (status: {response.status_code})")
        except requests.exceptions.RequestException as e:
            print(f"⚠ Cannot connect to Ollama at {self.base_url}")
            print(f"  Error: {e}")
            print("  Make sure Ollama is running: ollama serve")
    
    def generate(self, 
                 prompt: str, 
                 system_prompt: Optional[str] = None,
                 temperature: float = 0.7,
                 max_tokens: int = 1024,
                 stream: bool = False) -> str:
        """
        Generate text using Ollama
        
        Args:
            prompt: User prompt
            system_prompt: System prompt to set context
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
        
        Returns:
            Generated text
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": stream,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }
        
        if system_prompt:
            payload["system"] = system_prompt
        
        try:
            response = requests.post(
                self.api_generate,
                json=payload,
                timeout=120  # 2 minutes timeout
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get('response', '').strip()
            else:
                return f"Error: Ollama returned status {response.status_code}"
                
        except requests.exceptions.Timeout:
            return "Error: Request timed out. Try a smaller model or increase timeout."
        except requests.exceptions.RequestException as e:
            return f"Error: {str(e)}"
    
    def generate_with_context(self,
                             query: str,
                             context: str,
                             system_prompt: str,
                             temperature: float = 0.7,
                             max_tokens: int = 1024) -> str:
        """
        Generate answer based on context (RAG)
        
        Args:
            query: User question
            context: Retrieved context from documents
            system_prompt: System instructions
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
        
        Returns:
            Generated answer
        """
        # Construct prompt with context
        full_prompt = f"""Context:
{context}

Question: {query}

Answer based on the context above:"""
        
        return self.generate(
            prompt=full_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens
        )
    
    def list_models(self) -> List[str]:
        """Get list of available models"""
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get('models', [])
                return [m['name'] for m in models]
            return []
        except:
            return []
    
    def get_model_info(self) -> Dict:
        """Get information about current model"""
        return {
            "model_name": self.model,
            "base_url": self.base_url,
            "available_models": self.list_models()
        }
