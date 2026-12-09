
import torch
import librosa
import numpy as np

from transformers import pipeline

from model.text_encoder import TextEncoder


class AudioEncoder:

    def __init__(self, text_encoder=None):

        print("Loading Whisper audio model...")

        # Select CPU or GPU
        self.device = (
            0 if torch.cuda.is_available() else -1
        )

        # Load Whisper once
        self.whisper = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-base",
            device=self.device
        )

        print("Whisper loaded successfully!")

        # Reuse existing text encoder if provided
        # Otherwise, create one
        self.text_encoder = (
            text_encoder if text_encoder is not None
            else TextEncoder()
        )

        print("Audio encoder initialized successfully!")

    def transcribe_audio(self, audio_path):

        result = self.whisper(audio_path)

        transcript = result["text"].strip()

        return transcript

    def extract_features(self, audio_path):

        # Load audio and convert to mono, 16 kHz
        audio, sr = librosa.load(
            audio_path,
            sr=16000,
            mono=True
        )

        if len(audio) == 0:
            raise ValueError("Audio file is empty.")

        # 1. Pitch extraction
        if len(audio) >= 2048:
            pitch_values = librosa.yin(
                audio,
                fmin=50,
                fmax=500,
                sr=sr,
                frame_length=2048
            )

            pitch = float(np.median(pitch_values))
        else:
            pitch = 0.0

        # 2. Energy extraction (RMS energy)
        rms = librosa.feature.rms(y=audio)

        energy = float(np.mean(rms))

        # 3. Spectral centroid
        centroid_values = librosa.feature.spectral_centroid(
            y=audio,
            sr=sr
        )

        centroid = float(np.mean(centroid_values))

        # 4. Tempo extraction
        tempo_values = librosa.beat.tempo(
            y=audio,
            sr=sr
        )

        tempo = float(np.asarray(tempo_values).reshape(-1)[0])

        return {
            "pitch": pitch,
            "energy": energy,
            "spectral_centroid": centroid,
            "tempo": tempo
        }

    def encode(self, audio_path):

        print("Processing audio:", audio_path)

        # Step 1: Convert speech into text
        transcript = self.transcribe_audio(audio_path)

        print("Transcription completed:", transcript)

        # Step 2: Extract audio features
        features = self.extract_features(audio_path)

        # Step 3: Pass transcript through Text Encoder
        if transcript:
            text_result = self.text_encoder.encode(transcript)
        else:
            text_result = None

        # Step 4: Create final result
        result = {
            "transcript": transcript,
            "pitch": features["pitch"],
            "energy": features["energy"],
            "spectral_centroid": features["spectral_centroid"],
            "tempo": features["tempo"],
            "text_analysis": text_result
        }

        return result


if __name__ == "__main__":

    # Initialize audio encoder
    encoder = AudioEncoder()

    # Replace with your audio file path
    audio_path = "data/test_audio.wav"

    # Process audio
    result = encoder.encode(audio_path)

    print("\n========== AUDIO ENCODER RESULT ==========")

    print("Transcript:", result["transcript"])

    print("Pitch:", result["pitch"])

    print("Energy:", result["energy"])

    print(
        "Spectral Centroid:",
        result["spectral_centroid"]
    )

    print("Tempo:", result["tempo"])

    print("\nText Analysis:")
    print(result["text_analysis"])

    print("\nAudio processing completed!")
