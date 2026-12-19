"""One-shot voice script: save, list, and activate named voices.

A voice is a recording of one speaker in one language, with its transcript. It is saved
under data/voices/<language>/<name>.wav and is never used to speak another language.
The active voice per language is recorded in data/voices/active.json.
"""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

VOICES = Path("data/voices")
ACTIVE = "active.json"
LANGS = {"fr": "French", "en": "English"}
DEFAULT_RECOGNIZER = "parakeet-v3"  # decision Q34
VOICE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")


def _read_active(root: Path) -> dict[str, str]:
    try:
        data = json.loads((Path(root) / ACTIVE).read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def active_voices(root: Path = VOICES) -> dict[str, Path]:
    data, root = _read_active(root), Path(root)
    result: dict[str, Path] = {}
    for lang in LANGS:
        name = data.get(lang)
        if isinstance(name, str) and VOICE_NAME.fullmatch(name):
            wav = root / lang / f"{name}.wav"
            if wav.is_file():
                result[lang] = wav
    return result


def use_voice(lang: str, name: str | None, root: Path = VOICES) -> Path | None:
    if lang not in LANGS:
        raise ValueError(f"language {lang!r} is not supported: French (fr) and English (en) only")
    root = Path(root)
    data = _read_active(root)
    if name is None or name == "default":
        data.pop(lang, None)
        root.mkdir(parents=True, exist_ok=True)
        (root / ACTIVE).write_text(json.dumps(data, indent=2) + "\n")
        return None
    if not VOICE_NAME.fullmatch(name):
        raise ValueError(f"voice name {name!r}: use letters, digits and hyphens only")
    wav = root / lang / f"{name}.wav"
    if not wav.is_file():
        available = ", ".join(w.stem for w in list_voices(root)[lang]) or "(none)"
        raise ValueError(f"no {LANGS[lang]} voice named {name!r}; available: {available}")
    data[lang] = name
    root.mkdir(parents=True, exist_ok=True)
    (root / ACTIVE).write_text(json.dumps(data, indent=2) + "\n")
    return wav


def add_voice(src: Path, name: str, transcribe: Callable[[Path], tuple[str, str | None]], lang: str | None = None,
              root: Path = VOICES, max_s: float = 20.0, min_s: float = 3.0, start_s: float = 0.0,
              activate: bool = True) -> Path:
    if not VOICE_NAME.fullmatch(name):
        raise ValueError(f"voice name {name!r}: use letters, digits and hyphens only")
    if start_s < 0:
        raise ValueError(f"start offset {start_s!r} must be zero or positive")
    if lang is not None and lang not in LANGS:
        raise ValueError(f"language {lang!r} is not supported: French (fr) and English (en) only")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "voice.wav"
        cmd = ["ffmpeg", "-loglevel", "error", "-y"]
        if start_s > 0:
            cmd += ["-ss", str(start_s)]
        cmd += ["-i", str(src), "-t", str(max_s), "-af", "loudnorm=I=-18:TP=-2:LRA=11",
                "-ar", "24000", "-ac", "1", str(wav)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0 or not wav.exists():
            raise ValueError(f"cannot read {src} as audio: {done.stderr.strip()[:200]}")
        seconds = sf.info(wav).duration
        if seconds < min_s:
            raise ValueError(f"{src} is too short: {seconds:.1f} s of audio, at least {min_s:.0f} s are needed")
        text, detected = transcribe(wav)
        if not text.strip():
            raise ValueError(f"no speech found in {src}")
        lang = lang or detected
        if lang is None:
            raise ValueError("the language of the recording is unknown: pass --lang fr or --lang en")
        if lang not in LANGS:
            raise ValueError(f"language {lang!r} is not supported: French (fr) and English (en) only")
        out = Path(root) / lang / f"{name}.wav"
        if out.exists():  # its transcript may have been corrected by hand
            raise ValueError(f"a {LANGS[lang]} voice named {name!r} exists already: choose another name or delete {out}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(wav.read_bytes())
        out.with_suffix(".txt").write_text(text.strip() + "\n")
    if activate:
        use_voice(lang, name, root=root)
    return out


def say(text: str, lang: str, adapter, name: str | None = None, root: Path = VOICES,
        out: Path = Path("data/tts_out/preview.wav")) -> Path:
    """Speak one sentence with a saved voice (the active one by default), to hear a clone before using it."""
    if lang not in LANGS:
        raise ValueError(f"language {lang!r} is not supported: French (fr) and English (en) only")
    if name is not None and not VOICE_NAME.fullmatch(name):
        raise ValueError(f"voice name {name!r}: use letters, digits and hyphens only")
    wav = Path(root) / lang / f"{name}.wav" if name else active_voices(root).get(lang)
    if wav is None or not wav.is_file():
        raise ValueError(f"no {LANGS[lang]} voice {'named ' + repr(name) if name else 'is active'}: add one first")
    chunks = list(adapter.synthesize(text, lang, wav, ""))
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, np.concatenate([audio for audio, _ in chunks]), chunks[0][1])
    return out


def list_voices(root: Path = VOICES) -> dict[str, list[Path]]:
    return {lang: sorted((Path(root) / lang).glob("*.wav")) for lang in LANGS}


def recognizer_transcribe(candidate: str) -> Callable[[Path], tuple[str, str | None]]:
    """A transcribe function backed by one of the benchmark's speech recognizers."""
    from bench.stt import load_audio_16k_mono
    from bench.stt_adapters import ADAPTERS

    adapter = ADAPTERS[candidate]()
    adapter.load()

    def transcribe(wav: Path) -> tuple[str, str | None]:
        adapter.start()
        adapter.feed(load_audio_16k_mono(wav))
        final = adapter.finish()
        language = final.language
        if language is None:
            from agent.stt import guess_language

            language = guess_language(final.text)
        return final.text, language

    return transcribe


def main():
    ap = argparse.ArgumentParser(description="Add, list, or activate voices.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add", help="turn one audio file into a named voice")
    add.add_argument("file", type=Path)
    add.add_argument("--name", required=True)
    add.add_argument("--lang", choices=sorted(LANGS))
    add.add_argument("--start", type=float, default=0.0)
    add.add_argument("--max-s", type=float, default=20.0)
    add.add_argument("--no-activate", action="store_true")
    add.add_argument("--recognizer", default=DEFAULT_RECOGNIZER)
    use = sub.add_parser("use", help="make a saved voice active for a language (or 'default')")
    use.add_argument("name")
    use.add_argument("--lang", required=True, choices=sorted(LANGS))
    sub.add_parser("list")
    sp = sub.add_parser("say", help="speak a sentence with a voice, to check it")
    sp.add_argument("text")
    sp.add_argument("--lang", required=True, choices=sorted(LANGS))
    sp.add_argument("--name", help="a saved voice (default: the active one)")
    sp.add_argument("--out", type=Path, default=Path("data/tts_out/preview.wav"))
    a = ap.parse_args()
    if a.cmd == "say":
        from bench.tts_adapters import PocketTTS

        try:
            print(f"Saved {say(a.text, a.lang, PocketTTS(), a.name, out=a.out)}: listen with `afplay {a.out}`")
        except ValueError as e:
            raise SystemExit(f"Nothing spoken: {e}")
        return
    if a.cmd == "list":
        active = active_voices()
        for lang, wavs in list_voices().items():
            chosen = active[lang].stem if lang in active else None
            if not wavs:
                print(f"{LANGS[lang]}: (none, default)")
            else:
                labels = [f"{w.stem} (active)" if w.stem == chosen else w.stem for w in wavs]
                suffix = "" if chosen else " (default)"
                print(f"{LANGS[lang]}: {', '.join(labels)}{suffix}")
        return
    if a.cmd == "use":
        try:
            chosen = use_voice(a.lang, a.name)
        except ValueError as e:
            raise SystemExit(f"Voice not changed: {e}")
        if chosen is None:
            print(f"{LANGS[a.lang]} voice reset to default.")
        else:
            print(f"{LANGS[a.lang]} voice set to {chosen.stem!r}: {chosen}")
        return
    try:
        out = add_voice(a.file, a.name, recognizer_transcribe(a.recognizer), a.lang,
                        max_s=a.max_s, start_s=a.start, activate=not a.no_activate)
    except ValueError as e:
        raise SystemExit(f"Voice not added: {e}")
    txt = out.with_suffix(".txt")
    print(f"Voice {a.name!r} saved as a {LANGS[out.parent.name]} voice: {out}")
    print("Status: active" if not a.no_activate else "Status: saved (not active)")
    print(f"Transcript: {txt.read_text().strip()}")
    print(f"Check it against the recording. If a word is wrong, correct it in {txt}")


if __name__ == "__main__":
    main()
