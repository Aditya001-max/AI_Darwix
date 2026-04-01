"""
Empathy Engine - Emotionally Intelligent TTS Service
Detects emotion in text and modulates vocal parameters accordingly.
"""

from flask import Flask, request, jsonify, render_template, send_from_directory
import os
import uuid
import time
from emotion_engine import EmotionDetector
from tts_engine import TTSEngine

app = Flask(__name__)

AUDIO_DIR = os.path.join(os.path.dirname(__file__), "static", "audio")
os.makedirs(AUDIO_DIR, exist_ok=True)

emotion_detector = EmotionDetector()
tts_engine = TTSEngine(audio_dir=AUDIO_DIR)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/synthesize", methods=["POST"])
def synthesize():
    """
    Main endpoint: accepts text, detects emotion, generates modulated audio.
    Returns: emotion data + audio file URL
    """
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field"}), 400

    text = data["text"].strip()
    if not text:
        return jsonify({"error": "Text cannot be empty"}), 400

    if len(text) > 1000:
        return jsonify({"error": "Text too long (max 1000 characters)"}), 400

    # Step 1: Detect emotion
    emotion_result = emotion_detector.detect(text)

    # Step 2: Map emotion → vocal parameters
    voice_params = tts_engine.get_voice_params(emotion_result)

    # Step 3: Generate audio with modulated parameters
    filename = f"audio_{uuid.uuid4().hex[:8]}.mp3"
    filepath = os.path.join(AUDIO_DIR, filename)
    tts_engine.synthesize(text, voice_params, filepath)

    # Clean up old files (keep last 20)
    _cleanup_old_files(AUDIO_DIR, keep=20)

    return jsonify({
        "emotion": emotion_result["primary_emotion"],
        "emotion_scores": emotion_result["scores"],
        "intensity": emotion_result["intensity"],
        "voice_params": voice_params,
        "audio_url": f"/static/audio/{filename}",
        "text": text,
    })


@app.route("/static/audio/<filename>")
def serve_audio(filename):
    return send_from_directory(AUDIO_DIR, filename)


def _cleanup_old_files(directory, keep=20):
    files = sorted(
        [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith(".mp3")],
        key=os.path.getmtime
    )
    for f in files[:-keep]:
        try:
            os.remove(f)
        except Exception:
            pass


if __name__ == "__main__":
    print("Empathy Engine starting on http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
