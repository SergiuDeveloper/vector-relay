"""Record a video's narration with ElevenLabs: video/scripts/<name>.json (a list of lines) becomes
video/build/<name>/audio/vN.mp3, plus vN.json with each word's start time, so the renderer can click on cue.

The key is read from ELEVENLABS_API_KEY in the environment, or from the macOS Keychain under that name; it is never
written to disk here. With --say, the macOS voice Daniel stands in (no key needed; word times estimated).

Usage: python3 -I video/narrate.py <name> [--say | --tempo-only] [line numbers]
"""
import base64
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
VOICE = os.environ.get("VOICE", "cjVigY5qzO86Huf0OWal")   # Eric: smooth, confident narrator
MODEL = os.environ.get("VOICE_MODEL", "eleven_v4")
TEMPO = float(os.environ.get("TEMPO", "1.12"))   # played a little faster afterwards, pitch kept
SAY = [("VectorRelay", "Vector Relay"), ("vector-relay.com", "vector relay dot com"), ("DQL", "D-Q-L"), ("IMDb", "I-M-D-B")]
norm = lambda w: re.sub(r"[^a-z0-9]", "", w.lower())


def api_key() -> str:
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        key = subprocess.run(["security", "find-generic-password", "-s", "ELEVENLABS_API_KEY", "-w"],
                             capture_output=True, text=True).stdout.strip()
    if not key:
        sys.exit("Set ELEVENLABS_API_KEY, or add it to the Keychain under that name (or use --say).")
    return key


def duration(f: str) -> float:
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f]))


class Narration:
    def __init__(self, name: str):
        self.lines = json.load(open(os.path.join(HERE, "scripts", f"{name}.json")))
        self.out = os.path.join(HERE, "build", name, "audio")
        os.makedirs(self.out, exist_ok=True)

    def spoken(self, i: int) -> str:
        text = self.lines[i]
        for a, b in SAY:
            text = re.sub(r"(?<![A-Za-z-])" + re.escape(a) + r"(?![A-Za-z])", b, text)
        return text

    @staticmethod
    def words_of(chars, starts):
        words, cur, start = [], "", None
        for ch, t in zip(chars, starts):
            if ch.isspace():
                if norm(cur):
                    words.append({"w": norm(cur), "t": round(start, 3)})
                cur, start = "", None
            else:
                if start is None:
                    start = t
                cur += ch
        if norm(cur):
            words.append({"w": norm(cur), "t": round(start, 3)})
        return words

    def eleven(self, i: int) -> str:
        body = json.dumps({"text": self.spoken(i), "model_id": MODEL,
                           "previous_text": " ".join(self.lines[:i])[-400:] or None,
                           "next_text": " ".join(self.lines[i + 1:])[:400] or None}).encode()
        req = urllib.request.Request(
            f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE}/with-timestamps?output_format=mp3_44100_128",
            data=body, headers={"xi-api-key": api_key(), "Content-Type": "application/json"})
        d = json.load(urllib.request.urlopen(req, timeout=180))
        open(f"{self.out}/v{i + 1}.raw.mp3", "wb").write(base64.b64decode(d["audio_base64"]))
        al = d["alignment"]
        json.dump(self.words_of(al["characters"], al["character_start_times_seconds"]), open(f"{self.out}/v{i + 1}.raw.json", "w"))
        return self.faster(i)

    def faster(self, i: int) -> str:
        """vN.raw.mp3 -> vN.mp3 at TEMPO, with the word times scaled to match."""
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", f"{self.out}/v{i + 1}.raw.mp3", "-af", f"atempo={TEMPO}",
                        "-b:a", "128k", f"{self.out}/v{i + 1}.mp3"], check=True)
        words = json.load(open(f"{self.out}/v{i + 1}.raw.json"))
        json.dump([{**w, "t": round(w["t"] / TEMPO, 3)} for w in words], open(f"{self.out}/v{i + 1}.json", "w"))
        return f"v{i + 1}: {duration(f'{self.out}/v{i + 1}.mp3'):.1f} s"

    def say(self, i: int) -> str:
        aiff = f"{self.out}/v{i + 1}.aiff"
        subprocess.run(["say", "-v", "Daniel", "-r", "175", "-o", aiff, self.spoken(i)], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", aiff, "-b:a", "128k", f"{self.out}/v{i + 1}.mp3"], check=True)
        os.remove(aiff)
        dur = duration(f"{self.out}/v{i + 1}.mp3")
        text = self.spoken(i)
        json.dump(self.words_of(text, [dur * k / len(text) for k in range(len(text))]), open(f"{self.out}/v{i + 1}.json", "w"))
        return f"v{i + 1}: {dur:.1f} s (stand-in voice)"


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    names = [a for a in args if not a.startswith("--") and not a.isdigit()]
    if len(names) != 1:
        sys.exit(__doc__)
    n = Narration(names[0])
    fn = n.say if "--say" in args else n.faster if "--tempo-only" in args else n.eleven
    only = [int(a) - 1 for a in args if a.isdigit()] or range(len(n.lines))
    with cf.ThreadPoolExecutor(3) as ex:
        for r in ex.map(fn, only):
            print(r, flush=True)
