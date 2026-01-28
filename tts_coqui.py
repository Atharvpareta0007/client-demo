# tts_coqui.py - Streamlit Cloud Compatible Version
from gtts import gTTS
import os

def text_to_speech(text: str, output_file: str = "output.mp3"):
    """
    Convert text to speech using gTTS (Google Text-to-Speech)
    This is lightweight and works well on Streamlit Cloud
    """
    print("Generating speech with gTTS...")
    
    try:
        # Ensure output file has .mp3 extension
        if not output_file.endswith('.mp3'):
            output_file = output_file.rsplit('.', 1)[0] + '.mp3'
        
        tts = gTTS(text=text, lang='en', slow=False)
        tts.save(output_file)
        print(f"Audio saved to: {output_file}")
        return output_file
        
    except Exception as e:
        print(f"TTS Error: {e}")
        raise e
