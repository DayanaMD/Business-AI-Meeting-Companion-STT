import torch
from transformers import pipeline
import requests

# Сваляне на тестовото аудио, ако го няма в папката
url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMSkillsNetwork-GPXX04C6EN/Testing%20speech%20to%20text.mp3"
audio_data = requests.get(url).content
with open('downloaded_audio.mp3', 'wb') as f:
    f.write(audio_data)
print("File downloaded successfully")

# Извикване на Whisper pipeline
pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-tiny.en",
    chunk_length_s=30,
)

sample = 'downloaded_audio.mp3'

# Изпълнение на разпознаването
prediction = pipe(sample, batch_size=8)["text"]
print("\n--- Transcription Result ---")
print(prediction)
