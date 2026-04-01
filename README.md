# The Empathy Engine

> *Emotionally intelligent Text-to-Speech — detecting feeling in text and modulating voice to match.*

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Flask](https://img.shields.io/badge/Flask-2.3%2B-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

<h2>Demo View</h2> 

![Output](Output\image1.png) 

<h2>Input Given</h2> 

![Output](Output\image2.png) 
<h2>Output</h2> 

![Output](Output\image3.png)    

---

## What It Does

The Empathy Engine bridges the gap between robotic TTS and genuinely expressive speech. It:

1. **Detects emotion** in input text using a 7-class HuggingFace transformer model (`j-hartmann/emotion-english-distilroberta-base`), with VADER as a reliable fallback.
2. **Measures intensity** — how strongly the emotion is expressed — using linguistic markers (amplifiers, SHOUTING, punctuation).
3. **Modulates three vocal parameters** — rate (speed), pitch, and volume — based on a carefully designed emotion→voice mapping, scaled by intensity.
4. **Generates audio** via Google TTS (gTTS) with pydub + librosa for audio processing.
5. **Serves a web UI** with live emotion breakdown, parameter meters, and an embedded audio player.

---

## Project Structure

```
empathy-engine/
├── app.py              # Flask web server + API endpoint
├── emotion_engine.py   # Emotion detection (transformer + VADER fallback)
├── tts_engine.py       # TTS synthesis + vocal parameter modulation
├── cli.py              # Command-line interface
├── requirements.txt
├── templates/
│   └── index.html      # Web UI
└── static/
    └── audio/          # Generated audio files (auto-cleaned)
```

---

## Setup & Installation

### Prerequisites
- Python 3.9+
- `ffmpeg` (required by pydub for audio processing)

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg

# Windows: download from https://ffmpeg.org/download.html
```

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/empathy-engine.git
cd empathy-engine
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate.bat     # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
---

## Running the Application

### Web Interface (Recommended)
```bash
python app.py
```
Then open **http://localhost:5000** in your browser.

### CLI Mode
```bash

python cli.py "This is absolutely the best day ever!"
python cli.py --interactive
python cli.py "I'm frustrated beyond belief." --output angry.mp3
python cli.py "Surprising news just arrived." --json
```

---

## Design Choices

### Emotion Detection — Two-Layer Architecture

| Layer | Model | Emotions | Use Case |
|-------|-------|----------|----------|
| Primary | `j-hartmann/emotion-english-distilroberta-base` | joy, anger, sadness, fear, disgust, surprise, neutral | Full granularity |
| Fallback | VADER SentimentIntensityAnalyzer | positive→joy, negative→sadness/anger, neutral | Offline / lightweight |

The transformer model was chosen over TextBlob because it classifies **7 discrete emotions** rather than just positive/negative/neutral sentiment polarity. This is essential for distinguishing, say, *fear* from *sadness* — both negative but requiring very different vocal treatment.

### Intensity Scaling

Intensity is computed independently from text markers:

| Signal | Weight |
|--------|--------|
| Amplifier words (`very`, `extremely`, `absolutely`…) | +0.08 each |
| SHOUTING (3+ CAPS letters) | +0.08 |
| Strong adjectives (`best`, `worst`, `amazing`…) | +0.08 |
| Multiple `!!` | +0.08 |
| Diminishers (`slightly`, `kind of`…) | −0.06 each |
| `!` | +0.05 |

Intensity (0.0–1.0) then linearly scales how far the vocal parameters deviate from neutral:

```python
param = neutral + (base_param - neutral) * intensity
```

So `"This is good."` (intensity ≈ 0.5) → slight pitch raise.  
`"THIS IS THE BEST NEWS EVER!!!"` (intensity ≈ 0.95) → dramatic pitch and rate jump.

### Emotion → Voice Parameter Mapping

| Emotion | Rate | Pitch | Volume | Rationale |
|---------|------|-------|--------|-----------|
| 😊 Joy | +15% | +10% | +5% | Upbeat, bright, faster |
| 😲 Surprise | +10% | +15% | +8% | Alert, wide-eyed |
| 😠 Anger | +20% | −10% | +15% | Forceful, clipped, loud |
| 😨 Fear | +15% | +8% | −12% | Tense, rushed, quiet |
| 😢 Sadness | −18% | −12% | −12% | Slow, low, soft |
| 🤢 Disgust | −10% | −15% | −5% | Curt, flat |
| 😐 Neutral | 0% | 0% | 0% | Balanced baseline |

### Audio Processing Pipeline

```
Text → gTTS (base MP3) → pydub (speed change) → pydub (volume dB) → librosa (pitch shift) → output MP3
```

Speed is changed via frame rate manipulation (no quality loss).  
Pitch is shifted via `librosa.effects.pitch_shift` (PSOLA-based, preserves duration).

---

##  More Features Implemented

- **Granular Emotions** — 7 classes (joy, anger, sadness, fear, disgust, surprise, neutral)
- **Intensity Scaling** — stronger language = more extreme vocal modulation
- **Web Interface** — Flask + embedded audio player with live parameter meters
- **Emotion Breakdown Chart** — shows confidence scores for all 7 emotions
- **CLI Interface** — interactive mode + JSON output for scripting

---

##  Example

### `POST /synthesize`

**Request:**
```json
{ "text": "This is amazing news!" }
```

**Response:**
```json
{
  "emotion": "joy",
  "emotion_scores": { "joy": 0.87, "surprise": 0.09, "neutral": 0.04 },
  "intensity": 0.72,
  "voice_params": {
    "rate": 1.21,
    "pitch": 1.07,
    "volume": 1.04,
    "description": "Warm, bright, upbeat"
  },
  "audio_url": "/static/audio/audio_a3f92b10.mp3",
  "text": "Project Done"
}
```

---

##  License

MIT — free to use, modify, and distribute.
