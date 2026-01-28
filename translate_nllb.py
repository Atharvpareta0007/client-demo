# translate_nllb.py - Streamlit Cloud Compatible Version
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

@st.cache_resource
def load_nllb_model():
    """Load NLLB model with caching for Streamlit"""
    model_name = "facebook/nllb-200-distilled-600M"
    print("Loading NLLB Model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    # Use CPU for Streamlit Cloud
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print(f"NLLB Model loaded on device: {device}")
    
    return tokenizer, model

class NLLBTranslator:
    def __init__(self, target_lang="fra_Latn", source_lang="eng_Latn"):
        self.tokenizer, self.model = load_nllb_model()
        self.source_lang = source_lang
        self.target_lang = target_lang

    def translate(self, text: str) -> str:
        # Set source language
        self.tokenizer.src_lang = self.source_lang
        
        inputs = self.tokenizer(text, return_tensors="pt")
        # Move inputs to same device as model
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        
        generated_tokens = self.model.generate(
            **inputs,
            forced_bos_token_id=self.tokenizer.lang_code_to_id[self.target_lang],
            max_length=256
        )
        return self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
