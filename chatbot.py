"""
RAG Chatbot - Interactive command-line interface
"""

from rag_pipeline import RAGPipeline
import sys

def print_banner():
    """Print welcome banner"""
    print("\n" + "=" * 70)
    print("  LOCAL RAG CHATBOT")
    print("  Ask questions about your documents!")
    print("=" * 70)

def main():
    """Run the chatbot"""
    print_banner()
    
    # Check if we should rebuild the index
    rebuild = '--rebuild' in sys.argv or '-r' in sys.argv
    
    # Initialize RAG pipeline
    try:
        pipeline = RAGPipeline(force_rebuild=rebuild)
    except Exception as e:
        print(f"\n✗ Error initializing pipeline: {e}")
        print("\nTroubleshooting:")
        print("  1. Make sure Ollama is running: ollama serve")
        print("  2. Check that documents exist in ./documents folder")
        print("  3. Try rebuilding the index: python chatbot.py --rebuild")
        return
    
    # Show stats
    print("\nPipeline Statistics:")
    stats = pipeline.get_stats()
    print(f"  Documents indexed: {stats['vector_store']['total_vectors']}")
    print(f"  Embedding model: {stats['embedding_model']['model_name']}")
    print(f"  LLM model: {stats['llm_model']['model_name']}")
    
    # Start chat
    pipeline.chat()

if __name__ == "__main__":
    main()
