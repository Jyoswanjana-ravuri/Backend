import os
import sys
import sys
from datasets import load_dataset, Audio
from dotenv import load_dotenv
import subprocess
from static_ffmpeg import add_paths

# Add ffmpeg to path for MP3 conversion
add_paths()

# Load environment variables (including HF_TOKEN)
load_dotenv()

# Add parent directory to python path so it can find the DB module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from DB.db import SessionLocal, Shloka

AUDIO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "DB", "audio"))

def fetch_and_save_audio():
    print(f"Ensuring audio directory exists: {AUDIO_DIR}")
    os.makedirs(AUDIO_DIR, exist_ok=True)
    
    print("Loading JDhruv14/Bhagavad-Gita_Audio dataset from Hugging Face...")
    # Using the HF_TOKEN to authenticate with Hub
    dataset = load_dataset("JDhruv14/Bhagavad-Gita_Audio", split="train", token=os.getenv("HF_TOKEN"))
    
    # Crucial Fix: Disable internal ML audio decoding to avoid torchcodec DLL crashes on Windows
    # Instead, we just retrieve the raw WAV bytes directly!
    dataset = dataset.cast_column("audio", Audio(decode=False))
    
    db = SessionLocal()
    
    count = 0
    print(f"Dataset loaded with {len(dataset)} items.")
    for item in dataset:
        try:
            # Let's inspect keys briefly if it's the first item
            if count == 0:
                print("First item keys: ", item.keys())            
            # typical keys: 'chapter', 'verse', 'audio'
            # adjust these if the dataset has different column names like 'chapter_id', 'verse_id' or 'id'
            # For JDhruv14 dataset, they often use 'chapter' and 'verse'
            shloka_id = item.get('shloka_id')
            if not shloka_id:
                # Fallback to old behavior if shloka_id is missing
                chapter = int(item.get('chapter', item.get('Chapter', 1)))
                verse = int(item.get('verse', item.get('Verse', 1)))
                shloka_id = f"{chapter}_{verse}"
            audio_data = item.get('audio')
            if not audio_data or 'bytes' not in audio_data:
                continue
            audio_bytes = audio_data['bytes']
            
            file_path = os.path.join(AUDIO_DIR, f"{shloka_id}.mp3")
            
            # If MP3 doesn't exist, we need to convert from dataset
            if not os.path.exists(file_path):
                # Temporary WAV file path
                temp_wav = os.path.join(AUDIO_DIR, f"temp_{shloka_id}.wav")
                with open(temp_wav, 'wb') as f:
                    f.write(audio_bytes)
                
                # Convert WAV to MP3 using ffmpeg
                try:
                    subprocess.run([
                        "ffmpeg", "-y", "-i", temp_wav,
                        "-acodec", "libmp3lame",
                        file_path
                    ], capture_output=True, check=True)
                finally:
                    # Clean up temp WAV
                    if os.path.exists(temp_wav):
                        os.remove(temp_wav)
            
            count += 1
            if count % 100 == 0:
                print(f"Processed {count} audio files...")
                
        except Exception as e:
            print(f"Error processing item: {e}")
            
    print(f"Successfully processed {count} audio files.")
    db.close()

if __name__ == "__main__":
    fetch_and_save_audio()
