# tts_coqui.py - Streamlit Cloud Compatible Version
from gtts import gTTS
import os
import tempfile

def text_to_speech(text: str, output_file: str = "output.mp3"):
    """
    Convert text to speech using gTTS (Google Text-to-Speech)
    This is lightweight and works well on Streamlit Cloud
    """
    print(f"Generating speech for: '{text[:50]}...'")
    
    try:
        # Ensure output file has .mp3 extension
        if not output_file.endswith('.mp3'):
            output_file = output_file.rsplit('.', 1)[0] + '.mp3'
        
        # Clean the text - gTTS doesn't handle some characters well
        clean_text = text.strip()
        if not clean_text:
            clean_text = "No text to speak"
        
        # Limit text length to avoid timeout
        if len(clean_text) > 5000:
            clean_text = clean_text[:5000]
            print("Text truncated to 5000 characters")
        
        tts = gTTS(text=clean_text, lang='en', slow=False)
        tts.save(output_file)
        
        # Verify file was created
        if os.path.exists(output_file) and os.path.getsize(output_file) > 0:
            print(f"Audio saved to: {output_file} ({os.path.getsize(output_file)} bytes)")
            return output_file
        else:
            raise Exception("Audio file was not created properly")
        
    except Exception as e:
        print(f"TTS Error: {e}")
        # Create a simple error audio or return None
        raise e
