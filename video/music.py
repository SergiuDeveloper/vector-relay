"""Compose the music bed with the ElevenLabs music API: video/build/music.mp3 (shared by every video).

The key comes from ELEVENLABS_API_KEY in the environment or the macOS Keychain, as in narrate.py.
Usage: python3 -I video/music.py [seconds] ["prompt"]
"""
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from narrate import HERE, api_key  # noqa: E402

PROMPT = ("Modern, optimistic product-launch background music for a tech explainer video. Light electronic pop, soft "
          "plucked synths, warm pads, gentle four-on-the-floor beat at about 112 BPM, bright but calm, no vocals, "
          "no big drops, steady energy so a voice-over sits on top, clean ending.")

if __name__ == "__main__":
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 90
    prompt = sys.argv[2] if len(sys.argv) > 2 else PROMPT
    body = json.dumps({"prompt": prompt, "music_length_ms": int(seconds * 1000), "model_id": "music_v1"}).encode()
    req = urllib.request.Request("https://api.elevenlabs.io/v1/music?output_format=mp3_44100_128", data=body,
                                 headers={"xi-api-key": api_key(), "Content-Type": "application/json"})
    audio = urllib.request.urlopen(req, timeout=600).read()
    out = os.path.join(HERE, "build", "music.mp3")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "wb").write(audio)
    print(f"{out}: {len(audio) / 1e6:.1f} MB")
