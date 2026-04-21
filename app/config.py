"""
Central Configuration Management for NIT JSR Chatbot

Supports both OpenAI and Local HuggingFace models.
All settings loaded from environment variables (.env file).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(env_path)
else:
    print("⚠️  Warning: .env file not found. Using defaults.")
    print("   Create .env from .env.example")


class Config:
    """Central configuration object."""
    
    # Model Selection
    MODEL_TYPE = os.getenv("MODEL_TYPE", "openai").lower()  # "openai" or "local"
    
    # OpenAI Configuration
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    OPENAI_TEMPERATURE = 0.02
    OPENAI_MAX_TOKENS = 1200
    
    # HuggingFace Configuration
    HF_TOKEN = os.getenv("HF_TOKEN", None)
    HF_MODEL_ID = os.getenv("HF_MODEL_ID", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    
    # Local Model Configuration
    LOCAL_ADAPTER_PATH = os.getenv("LOCAL_ADAPTER_PATH", "")
    LOCAL_MODEL_TEMPERATURE = float(os.getenv("LOCAL_MODEL_TEMPERATURE", "0.2"))
    LOCAL_MODEL_MAX_LENGTH = int(os.getenv("LOCAL_MODEL_MAX_LENGTH", "200"))
    
    # Database Configuration
    CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")
    VECTOR_EMBEDDING_MODEL = os.getenv("VECTOR_EMBEDDING_MODEL", "text-embedding-3-small")
    
    # Application Configuration
    MAX_RETRIEVAL_DOCS = int(os.getenv("MAX_RETRIEVAL_DOCS", "10"))
    CONTEXT_LENGTH = int(os.getenv("CONTEXT_LENGTH", "1200"))
    STREAMLIT_THEME = os.getenv("STREAMLIT_THEME", "light")
    
    # Debugging
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    
    @staticmethod
    def validate():
        """Validate configuration."""
        if Config.MODEL_TYPE == "openai":
            if not Config.OPENAI_API_KEY:
                raise ValueError(
                    "❌ OpenAI API key not found!\n"
                    "   Add OPENAI_API_KEY to .env file"
                )
            print("✅ OpenAI configuration loaded")
        
        elif Config.MODEL_TYPE == "local":
            if not Config.LOCAL_ADAPTER_PATH:
                print("⚠️  Warning: Local adapter path is not set")
                print("   Train a new adapter and set LOCAL_ADAPTER_PATH in .env")
            else:
                adapter_path = Path(Config.LOCAL_ADAPTER_PATH)
                if not adapter_path.exists():
                    print(f"⚠️  Warning: Local adapter not found at {Config.LOCAL_ADAPTER_PATH}")
                    print("   Run: python finetune_mistral_lora.py")
                else:
                    print(f"✅ Local model configured (adapter at {Config.LOCAL_ADAPTER_PATH})")
        
        else:
            raise ValueError(
                f"❌ Invalid MODEL_TYPE: {Config.MODEL_TYPE}\n"
                "   Must be 'openai' or 'local'"
            )
        
        return True
    
    @staticmethod
    def get_summary():
        """Print configuration summary."""
        print("\n" + "="*70)
        print("⚙️  CONFIGURATION SUMMARY")
        print("="*70)
        print(f"Model Type: {Config.MODEL_TYPE.upper()}")
        
        if Config.MODEL_TYPE == "openai":
            print(f"  OpenAI Model: {Config.OPENAI_MODEL}")
            print(f"  Temperature: {Config.OPENAI_TEMPERATURE}")
        else:
            print(f"  HF Model: {Config.HF_MODEL_ID}")
            print(f"  LoRA Adapter: {Config.LOCAL_ADAPTER_PATH}")
            print(f"  Temperature: {Config.LOCAL_MODEL_TEMPERATURE}")
        
        print(f"\nDatabase: {Config.CHROMA_DB_PATH}")
        print(f"Retrieval Docs: {Config.MAX_RETRIEVAL_DOCS}")
        print(f"Context Length: {Config.CONTEXT_LENGTH} chars")
        print("="*70 + "\n")


# Validate on import
try:
    Config.validate()
except ValueError as e:
    print(str(e))
    raise


if __name__ == "__main__":
    Config.get_summary()
