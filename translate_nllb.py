# translate_nllb.py - Streamlit Cloud Compatible Version (Memory Optimized)
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Use smaller distilled model for Streamlit Cloud (less memory)
MODEL_NAME = "facebook/nllb-200-distilled-600M"

@st.cache_resource
def load_nllb_model():
    """Load NLLB model with caching for Streamlit"""
    print("Loading NLLB Model...")
    
    # Load with low memory settings
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,  # Use float32 for CPU
        low_cpu_mem_usage=True  # Reduce memory during loading
    )
    
    print(f"NLLB Model loaded successfully")
    return tokenizer, model

class NLLBTranslator:
    def __init__(self, target_lang="fra_Latn", source_lang="eng_Latn"):
        self.tokenizer, self.model = load_nllb_model()
        self.source_lang = source_lang
        self.target_lang = target_lang

    def translate(self, text: str) -> str:
        try:
            # Set source language
            self.tokenizer.src_lang = self.source_lang
            
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            
            generated_tokens = self.model.generate(
                **inputs,
                forced_bos_token_id=self.tokenizer.lang_code_to_id[self.target_lang],
                max_length=256,
                num_beams=2,  # Reduce beam search to save memory
                early_stopping=True
            )
            
            result = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
            return result
            
        except Exception as e:
            print(f"Translation error: {e}")
            # Fallback: return original text with error note
            return f"[Translation failed: {text}]"
