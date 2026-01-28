# translate_nllb.py - Lightweight Translation for Streamlit Cloud
# Using deep-translator which uses Google Translate API (no heavy models needed)

from deep_translator import GoogleTranslator

# Language code mapping from NLLB format to Google Translate format
LANG_MAP = {
    "fra_Latn": "fr",   # French
    "deu_Latn": "de",   # German
    "spa_Latn": "es",   # Spanish
    "hin_Deva": "hi",   # Hindi
    "zho_Hans": "zh-CN", # Chinese Simplified
    "arb_Arab": "ar",   # Arabic
    "rus_Cyrl": "ru",   # Russian
}

class NLLBTranslator:
    """Lightweight translator using Google Translate API"""
    
    def __init__(self, target_lang="fra_Latn", source_lang="eng_Latn"):
        # Convert NLLB language codes to Google Translate codes
        self.source_lang = "en"  # Always English source
        self.target_lang = LANG_MAP.get(target_lang, "fr")  # Default to French
        
        print(f"Translator initialized: en → {self.target_lang}")

    def translate(self, text: str) -> str:
        try:
            if not text or not text.strip():
                return text
            
            # Use Google Translate via deep-translator (free, no API key needed)
            translator = GoogleTranslator(source='en', target=self.target_lang)
            result = translator.translate(text)
            
            print(f"Translated: '{text[:50]}...' → '{result[:50]}...'")
            return result
            
        except Exception as e:
            print(f"Translation error: {e}")
            # Fallback: return original text
            return f"[Translation unavailable] {text}"
