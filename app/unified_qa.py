"""
Unified QA Interface - Works with both OpenAI and Local Models

This module provides a single interface for question answering,
automatically selecting between OpenAI and local Mistral 7B.
"""

import os
from config import Config


class UnifiedQABot:
    """Unified QA Bot that works with any model type."""
    
    def __init__(self):
        """Initialize QA bot based on configuration."""
        self.model_type = Config.MODEL_TYPE
        
        if self.model_type == "openai":
            print("📌 Using OpenAI Model")
            from qa_bot import QABot
            self.bot = QABot()
        
        elif self.model_type == "local":
            print("📌 Using Local Mistral Model")
            from local_qa_bot import LocalMistralQABot
            self.bot = LocalMistralQABot(adapter_path=Config.LOCAL_ADAPTER_PATH)
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def answer_question(self, question: str, context: str = "", source_docs=None):
        """
        Answer a question using the configured model.
        
        Args:
            question: User question
            context: Optional retrieved context
            source_docs: Optional list of source documents (for OpenAI)
        
        Returns:
            str: The generated answer
        """
        if self.model_type == "openai":
            # OpenAI QABot expects different args
            return self.bot.answer(question, context)
        
        else:
            # Local model
            return self.bot.answer_question(question, context)
    
    def get_model_info(self):
        """Get information about current model."""
        if self.model_type == "openai":
            return {
                "type": "OpenAI",
                "model": Config.OPENAI_MODEL,
                "temperature": Config.OPENAI_TEMPERATURE,
            }
        else:
            return {
                "type": "Local Mistral 7B",
                "model": Config.HF_MODEL_ID,
                "adapter": Config.LOCAL_ADAPTER_PATH,
                "temperature": Config.LOCAL_MODEL_TEMPERATURE,
            }


if __name__ == "__main__":
    # Simple test
    print("\n" + "="*70)
    print("🧪 Testing Unified QA Bot")
    print("="*70 + "\n")
    
    Config.get_summary()
    
    print("Initializing QA bot...")
    qa_bot = UnifiedQABot()
    
    print("\nModel Info:")
    import json
    print(json.dumps(qa_bot.get_model_info(), indent=2))
    
    print("\n✅ Unified QA Bot ready!")
