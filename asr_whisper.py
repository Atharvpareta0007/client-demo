# asr_whisper.py - Streamlit Cloud Compatible Version
import os
import subprocess
import tempfile

# Import streamlit for caching decorator
try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False
    # Create a dummy decorator if streamlit is not available
    class st:
        @staticmethod
        def cache_resource(func):
            return func

import whisper
import torch

# Import speech_recognition only if available
try:
    import speech_recognition as sr
    SR_AVAILABLE = True
except ImportError:
    SR_AVAILABLE = False
    print("speech_recognition not available, using Whisper only")

def convert_to_wav(input_path: str) -> str:
    """Convert audio to WAV format using ffmpeg"""
    try:
        output_path = input_path.rsplit('.', 1)[0] + '_converted.wav'
        result = subprocess.run([
            'ffmpeg', '-i', input_path, '-ar', '16000', '-ac', '1', 
            '-c:a', 'pcm_s16le', '-y', output_path
        ], check=True, capture_output=True, text=True)
        return output_path
    except subprocess.CalledProcessError as e:
        print(f"FFmpeg conversion failed: {e.stderr}")
        return input_path
    except FileNotFoundError:
        print("FFmpeg not found, using original file")
        return input_path

def fallback_asr(audio_path: str) -> str:
    """Fallback ASR using speech_recognition library"""
    if not SR_AVAILABLE:
        return ""
        
    try:
        recognizer = sr.Recognizer()
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
            
        # Try Google Speech Recognition
        try:
            text = recognizer.recognize_google(audio_data)
            print(f"Google ASR result: '{text}'")
            return text
        except Exception as e:
            print(f"Google ASR failed: {e}")
            return ""
                
    except Exception as e:
        print(f"Fallback ASR error: {e}")
        return ""

@st.cache_resource
def load_whisper_model():
    """Load Whisper model with caching for Streamlit"""
    print("Loading Whisper Tiny model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    return whisper.load_model("tiny", device=device)

def speech_to_text(audio_path: str) -> str:
    """Convert speech to text using Whisper"""
    
    try:
        model = load_whisper_model()
    except Exception as e:
        print(f"Failed to load Whisper: {e}")
        print("Using fallback ASR...")
        return fallback_asr(audio_path)
    
    converted_path = None
    try:
        # Convert to WAV if needed
        if not audio_path.lower().endswith('.wav'):
            print("Converting audio to WAV format...")
            converted_path = convert_to_wav(audio_path)
            if converted_path != audio_path:
                audio_path = converted_path
        
        # Check if file exists and has content
        if not os.path.exists(audio_path):
            print(f"Audio file not found: {audio_path}")
            return fallback_asr(audio_path)
        
        file_size = os.path.getsize(audio_path)
        print(f"Audio file size: {file_size} bytes")
        
        if file_size < 1000:  # Less than 1KB
            print("Audio file too small, likely empty")
            return ""
        
        # Transcribe
        print("Starting transcription...")
        
        result = model.transcribe(
            audio_path, 
            fp16=False,  # Force FP32 for CPU
            language="en",
            task="transcribe"
        )
        
        text = result["text"].strip()
        print(f"Raw transcription result: '{text}'")
        
        # Clean up the result
        if text:
            # Remove extra spaces
            text = " ".join(text.split())
            text = text.strip(".,!?;:")
        
        print(f"Cleaned transcription: '{text}'")
        return text
        
    except Exception as e:
        print(f"ASR Error: {e}")
        print("Using fallback ASR...")
        return fallback_asr(audio_path)
        
    finally:
        # Cleanup converted file
        if converted_path and converted_path != audio_path and os.path.exists(converted_path):
            try:
                os.unlink(converted_path)
            except:
                pass
