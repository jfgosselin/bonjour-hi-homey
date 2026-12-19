# Make a voice

The agent speaks with [Pocket TTS](https://github.com/kyutai-labs/pocket-tts), which **clones a voice from a short recording**. There is no training step: the model reads 10 to 20 seconds of audio and speaks any new sentence in that voice. Each language has its own voice, and a voice is never used for the other language.

Without a voice of your own, the agent uses the built-in Pocket TTS voices (`alba` in English, `estelle` in French).

> Only clone a voice you have the right to use: your own, or that of a person who agreed to it. Voices stay in `mac/data/voices/`, which is in `.gitignore`.

## 1. One-time setup

```sh
brew install ffmpeg                 # cuts and converts the recording
uvx hf auth login                   # a free Hugging Face account
```

The voice-cloning weights are gated: open [huggingface.co/kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) while logged in and accept the terms. Without this, Pocket TTS can only speak its built-in voices.

## 2. Choose a good recording

What you feed the model is what you get back: noise, music and room echo are cloned too.

| Do | Avoid |
|---|---|
| One speaker, 10 to 20 s of continuous speech | Two voices, or music under the voice |
| A quiet room, the mic close to the mouth | Echo, street noise, phone-call quality |
| The tone you want to hear: calm, lively, deep | Shouting, whispering, laughing |
| Any format ffmpeg reads (mp3, m4a, wav...) | Clips shorter than 3 s (refused) |

If the clip has background noise, clean it first with a voice-isolation tool, then pick the cleanest 10 to 20 seconds.

## 3. Add the voice

All commands run from `mac/`:

```sh
cd mac
uv run python -m bench.voice add ~/Downloads/my-voice.mp3 --name narrator --lang en
```

The tool:

1. cuts `--max-s` seconds (default 20) starting at `--start` (default 0),
2. converts to 24 kHz mono and normalizes the loudness (`loudnorm`, -18 LUFS) so a quiet recording does not give a quiet voice,
3. writes `data/voices/en/narrator.wav` and its transcript `data/voices/en/narrator.txt` (made by Parakeet v3, check it),
4. makes it the active English voice in `data/voices/active.json` (pass `--no-activate` to only save it).

To use a better part of a longer recording, pick the slice:

```sh
uv run python -m bench.voice add interview.m4a --name narrator-2 --lang en --start 31.5 --max-s 17
```

## 4. Listen before you use it

```sh
uv run python -m bench.voice say "The living room lights are now on." --lang en
afplay data/tts_out/preview.wav
```

`--name narrator-2` previews a saved voice that is not active. Try several slices and keep the one that sounds most natural. Also try the soul's acknowledgment phrase (see [Write a soul](write-a-soul.md)): some short words sound odd in a cloned voice.

## 5. Switch, list, go back

```sh
uv run python -m bench.voice list                       # saved voices, the active one marked
uv run python -m bench.voice use narrator --lang en     # make a saved voice active
uv run python -m bench.voice use default --lang en      # back to the built-in voice
```

Restart the agent (`./agent/start.sh`) after a change: the voices load at start, so the first reply has no delay.

## Files

```
mac/data/voices/
├── active.json          {"en": "narrator", "fr": "narratrice"}
├── en/
│   ├── narrator.wav     24 kHz mono, loudness-normalized
│   └── narrator.txt     transcript (kept for other TTS models; Pocket TTS clones from the audio alone)
└── fr/
    └── ...
```

## Compare other TTS models

`bench/tts.py` measures other voice-cloning models (Qwen3-TTS 0.6B and 1.7B, OmniVoice) on the same voices, and `bench/rate.py` runs a blind listening test. The results go to `private/benchmarks/`, which is not committed. See [Re-evaluate the stack](../README.md#re-evaluate-the-stack).
