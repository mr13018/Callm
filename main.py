"""
Benodigde packages:
    - openai
    - requests
    - sounddevice
    - scipy
    - numpy
    - playsound

Installatievoorbeeld:
    pip install openai requests sounddevice scipy numpy playsound
"""

import os
import sys

import numpy as np
import requests
import sounddevice as sd
from openai import OpenAI
from playsound import playsound
from scipy.io.wavfile import write as wav_write

OPENAI_MODEL = "gpt-4o"
OPENAI_TRANSCRIBE_MODEL = "whisper-1"
ELEVENLABS_VOICE_ID = "YOUR_ELEVENLABS_VOICE_ID"
ELEVENLABS_TTS_URL = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"

client = OpenAI()


def record_audio(duration: float, sample_rate: int, output_file: str) -> None:
    """Neemt audio op met de microfoon en slaat dit als WAV-bestand op."""
    print(f"Opnemen gedurende {duration} seconden...")
    recording = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    max_val = np.max(np.abs(recording)) or 1.0
    scaled = np.int16(recording / max_val * 32767)
    wav_write(output_file, sample_rate, scaled)
    print(f"Audio opgeslagen als {output_file}")


def transcribe_audio(file_path: str) -> str:
    """Stuurt audio naar OpenAI (whisper-1) en retourneert de transcriptie als tekst."""
    with open(file_path, "rb") as audio_file:
        response = client.audio.transcriptions.create(model=OPENAI_TRANSCRIBE_MODEL, file=audio_file)
    return response.text


def chat_with_assistant(text: str) -> str:
    """Stuurt tekst naar OpenAI chatmodel en retourneert het antwoord als tekst."""
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": "Je bent een behulpzame Nederlandse assistent."},
            {"role": "user", "content": text},
        ],
        temperature=0.7,
    )
    return response.choices[0].message.content


def synthesize_with_elevenlabs(text: str, output_file: str) -> None:
    """Stuurt tekst naar ElevenLabs TTS en schrijft de ontvangen audio naar output_file."""
    api_key = os.getenv("ELEVENLABS_API_KEY")
    if not api_key:
        raise RuntimeError("ELEVENLABS_API_KEY ontbreekt in de environment")

    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {
        "text": text,
        "model_id": "eleven_monolingual_v1",
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.7},
    }

    response = requests.post(ELEVENLABS_TTS_URL, json=payload, headers=headers, timeout=60)
    response.raise_for_status()

    with open(output_file, "wb") as f:
        f.write(response.content)
    print(f"Gesynthetiseerde audio opgeslagen als {output_file}")


def main() -> None:
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        print("OPENAI_API_KEY ontbreekt in de environment", file=sys.stderr)
        sys.exit(1)

    input_file = "input.wav"
    output_file = "response.mp3"
    record_audio(duration=5.0, sample_rate=16000, output_file=input_file)

    print("Transcriberen met OpenAI...")
    transcript = transcribe_audio(input_file)
    print(f"Transcriptie: {transcript}")

    print("Vraag naar chatmodel sturen...")
    assistant_reply = chat_with_assistant(transcript)
    print(f"Antwoord: {assistant_reply}")

    print("Tekst naar ElevenLabs sturen...")
    synthesize_with_elevenlabs(assistant_reply, output_file)

    print("Antwoord afspelen...")
    playsound(output_file)


if __name__ == "__main__":
    main()
