#!/usr/bin/env python3
"""
Empathy Engine - CLI Interface
Usage:
    python cli.py "Your text here"
    python cli.py --interactive
"""

import argparse
import json
import os
import sys
import uuid

def run_cli():
    parser = argparse.ArgumentParser(
        description="🎙️  Empathy Engine — Emotionally-Modulated TTS",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py "This is absolutely amazing news!"
  python cli.py "I can't believe this happened, I'm so frustrated."
  python cli.py --interactive
  python cli.py "Hello world" --output my_audio.mp3
        """,
    )
    parser.add_argument("text", nargs="?", help="Text to synthesize")
    parser.add_argument("--output", "-o", default=None, help="Output audio file path")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive mode")
    parser.add_argument("--json", action="store_true", help="Output results as JSON")
    args = parser.parse_args()

    # Import engines
    sys.path.insert(0, os.path.dirname(__file__))
    from emotion_engine import EmotionDetector
    from tts_engine import TTSEngine

    audio_dir = os.path.join(os.path.dirname(__file__), "static", "audio")
    os.makedirs(audio_dir, exist_ok=True)

    print("🧠 Loading Empathy Engine...")
    detector = EmotionDetector()
    tts = TTSEngine(audio_dir=audio_dir)
    print("✅ Ready!\n")

    def process(text):
        print(f"📝 Text: {text}\n")
        result = detector.detect(text)
        voice_params = tts.get_voice_params(result)

        emotion = result["primary_emotion"]
        intensity = result["intensity"]
        emoji = result["voice_info"]["emoji"]
        color_desc = result["voice_info"]["description"]

        print(f"🎭 Detected Emotion : {emoji} {emotion.upper()}")
        print(f"⚡ Intensity         : {'█' * int(intensity * 10)}{'░' * (10 - int(intensity * 10))} {intensity:.2f}")
        print(f"🗣️  Voice Style       : {color_desc}")
        print(f"\n🔧 Vocal Parameters:")
        print(f"   Rate   : {voice_params['rate']:.2f}x  {'▶▶' if voice_params['rate'] > 1 else '▶' if voice_params['rate'] == 1 else '◀'}")
        print(f"   Pitch  : {voice_params['pitch']:.2f}x  {'↑' if voice_params['pitch'] > 1 else '→' if voice_params['pitch'] == 1 else '↓'}")
        print(f"   Volume : {voice_params['volume']:.2f}x  {'🔊' if voice_params['volume'] > 1 else '🔉'}")

        output_path = args.output or os.path.join(audio_dir, f"empathy_{uuid.uuid4().hex[:6]}.mp3")
        print(f"\n🎵 Generating audio → {output_path}")
        success = tts.synthesize(text, voice_params, output_path)

        if success:
            print(f"✅ Audio saved: {output_path}")
        else:
            print("❌ Audio generation failed.")

        if args.json:
            print(json.dumps({
                "text": text,
                "emotion": emotion,
                "intensity": intensity,
                "scores": result["scores"],
                "voice_params": voice_params,
                "audio_path": output_path if success else None,
            }, indent=2))

        return output_path if success else None

    if args.interactive:
        print("🎙️  Empathy Engine — Interactive Mode (type 'quit' to exit)\n")
        while True:
            try:
                text = input("Enter text: ").strip()
                if text.lower() in ("quit", "exit", "q"):
                    print("Goodbye! 👋")
                    break
                if text:
                    print()
                    process(text)
                    print("\n" + "─" * 50 + "\n")
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye! 👋")
                break
    elif args.text:
        process(args.text)
    else:
        parser.print_help()


if __name__ == "__main__":
    run_cli()
