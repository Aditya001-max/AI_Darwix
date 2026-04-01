"""
TTS Engine with Vocal Parameter Modulation
- Uses gTTS for base synthesis
- Uses pydub + librosa for pitch, rate, and volume modulation
- Applies intensity scaling: stronger emotion = more extreme modulation
"""

import os
import tempfile
from typing import Dict, Any


class TTSEngine:
    def __init__(self, audio_dir: str):
        self.audio_dir = audio_dir
        self._check_dependencies()

    def _check_dependencies(self):
        missing = []
        try:
            import gtts  # noqa
        except ImportError:
            missing.append("gTTS")
        try:
            import pydub  # noqa
        except ImportError:
            missing.append("pydub")
        if missing:
            print(f"⚠️  Optional deps missing: {missing}. Run: pip install {' '.join(missing)}")

    def get_voice_params(self, emotion_result: Dict[str, Any]) -> Dict[str, float]:
        """
        Map emotion + intensity → concrete vocal parameters.

        Intensity scaling: at intensity=0.5 (baseline), use base values.
        At intensity=1.0, apply full deviation from neutral.
        At intensity=0.0, collapse toward neutral.
        """
        from emotion_engine import EMOTION_VOICE_MAP

        emotion = emotion_result["primary_emotion"]
        intensity = emotion_result["intensity"]
        base = EMOTION_VOICE_MAP.get(emotion, EMOTION_VOICE_MAP["neutral"])

        # Intensity scale factor: 0.0 at minimum, 1.0 at intensity=1.0
        # Linear ramp: at intensity=0.5 → scale=0.5
        scale = intensity

        def interpolate(base_val, neutral=1.0):
            """Blend between neutral and base_val based on intensity scale."""
            return neutral + (base_val - neutral) * scale

        rate = interpolate(base["base_rate"])
        pitch = interpolate(base["base_pitch"])
        volume = interpolate(base["base_volume"])

        # Clamp to safe ranges
        rate = max(0.5, min(2.0, rate))
        pitch = max(0.5, min(2.0, pitch))
        volume = max(0.3, min(1.5, volume))

        return {
            "rate": round(rate, 3),
            "pitch": round(pitch, 3),
            "volume": round(volume, 3),
            "emotion": emotion,
            "description": base["description"],
        }

    def synthesize(self, text: str, voice_params: Dict[str, float], output_path: str) -> bool:
        """
        Generate audio file with modulated vocal parameters.
        Pipeline: gTTS → pydub (speed + volume) → librosa pitch shift → save
        """
        try:
            return self._synthesize_gtts(text, voice_params, output_path)
        except Exception as e:
            print(f"❌ TTS error: {e}")
            return self._synthesize_fallback(text, voice_params, output_path)

    def _synthesize_gtts(self, text: str, params: Dict, output_path: str) -> bool:
        from gtts import gTTS
        from pydub import AudioSegment
        import numpy as np

        # 1. Base synthesis with gTTS
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            base_path = f.name

        tts = gTTS(text=text, lang="en", slow=False)
        tts.save(base_path)

        # 2. Load with pydub
        audio = AudioSegment.from_mp3(base_path)
        os.unlink(base_path)

        # 3. Rate / speed modulation (change playback speed without pitch shift)
        rate = params.get("rate", 1.0)
        if abs(rate - 1.0) > 0.02:
            audio = self._change_speed(audio, rate)

        # 4. Volume modulation
        volume = params.get("volume", 1.0)
        if abs(volume - 1.0) > 0.02:
            db_change = 20 * np.log10(volume)
            audio = audio + db_change

        # 5. Pitch modulation via librosa
        pitch = params.get("pitch", 1.0)
        if abs(pitch - 1.0) > 0.02:
            audio = self._shift_pitch(audio, pitch)

        # 6. Export
        audio.export(output_path, format="mp3", bitrate="128k")
        return True

    def _change_speed(self, audio, speed_factor: float):
        """Change playback speed using pydub frame rate manipulation."""
        from pydub import AudioSegment

        # Resample to change perceived speed
        original_frame_rate = audio.frame_rate
        new_frame_rate = int(original_frame_rate * speed_factor)

        # Rebuild with new frame rate then reset to original so playback is faster/slower
        fast_audio = audio._spawn(audio.raw_data, overrides={"frame_rate": new_frame_rate})
        return fast_audio.set_frame_rate(original_frame_rate)

    def _shift_pitch(self, audio, pitch_factor: float):
        """Shift pitch using librosa without changing duration."""
        try:
            import librosa
            import soundfile as sf
            import numpy as np
            from pydub import AudioSegment
            import io

            # Export to wav bytes for librosa
            wav_buffer = io.BytesIO()
            audio.export(wav_buffer, format="wav")
            wav_buffer.seek(0)

            y, sr = librosa.load(wav_buffer, sr=None, mono=False)

            # Convert pitch_factor to semitones: 1.0 = 0 semitones, 1.10 ≈ +1.65 semitones
            import math
            n_steps = 12 * math.log2(pitch_factor)
            n_steps = max(-6.0, min(6.0, n_steps))  # cap at ±6 semitones

            if y.ndim == 1:
                y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)
            else:
                y_shifted = np.stack([
                    librosa.effects.pitch_shift(y[i], sr=sr, n_steps=n_steps)
                    for i in range(y.shape[0])
                ])

            # Write back
            out_buffer = io.BytesIO()
            sf.write(out_buffer, y_shifted.T if y_shifted.ndim > 1 else y_shifted, sr, format="WAV")
            out_buffer.seek(0)

            return AudioSegment.from_wav(out_buffer)
        except Exception as e:
            print(f"⚠️  Pitch shift failed (skipping): {e}")
            return audio

    def _synthesize_fallback(self, text: str, params: Dict, output_path: str) -> bool:
        """pyttsx3 offline fallback."""
        try:
            import pyttsx3
            from pydub import AudioSegment
            engine = pyttsx3.init()

            base_rate = 175
            rate = params.get("rate", 1.0)
            engine.setProperty("rate", int(base_rate * rate))

            volume = params.get("volume", 1.0)
            engine.setProperty("volume", min(1.0, volume))
            
            wav_path = output_path.replace(".mp3", ".wav")
            engine.save_to_file(text, wav_path)
            AudioSegment.from_wav(wav_path).export(output_path, format="mp3", bitrate="128k")
            os.remove(wav_path)
            engine.runAndWait()
            return True
        except Exception as e:
            print(f"❌ Fallback TTS also failed: {e}")
            return False
