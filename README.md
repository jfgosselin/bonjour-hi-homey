<p align="center"><img src="assets/icon.png" width="88" height="88" alt=""></p>

<h1 align="center">Bonjour-Hi</h1>

<p align="center">
A private, bilingual (French/English) voice assistant that runs entirely on your Mac.<br>
Talk to it from your iPhone or Apple Watch, control your Homey smart home, and give it a cloned voice and a personality of your own.
</p>

<p align="center">
<img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue">
<img alt="macOS on Apple Silicon" src="https://img.shields.io/badge/macOS-Apple%20Silicon-black">
<img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776ab">
<img alt="Built with Pipecat" src="https://img.shields.io/badge/built%20with-Pipecat-7c3aed">
<img alt="iOS 17+" src="https://img.shields.io/badge/iOS-17%2B-lightgrey">
<img alt="watchOS 10+" src="https://img.shields.io/badge/watchOS-10%2B-lightgrey">
</p>

---

You tap the sphere on your iPhone or Apple Watch and talk. The Mac hears you, understands French, English and the mix of both ("Allume le *living room light*"), switches your lights or reads your thermostat through Homey, plays music on your Sonos, remembers what you told it last week, and answers out loud in a voice you cloned, with a character you wrote.

No cloud AI, no account, no subscription. The models, the memory, the voices and the personality all stay on the Mac. (Music is the one exception: see [Privacy and security](#privacy-and-security).) The phone and the watch only carry audio, and the sphere on their screen moves with the agent's voice.

## Contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Where Pipecat fits](#where-pipecat-fits)
- [The stack and why](#the-stack-and-why)
- [Get started](#get-started)
- [Make it yours](#make-it-yours)
- [Project layout](#project-layout)
- [Privacy and security](#privacy-and-security)
- [Re-evaluate the stack](#re-evaluate-the-stack)
- [Development](#development)
- [License and credits](#license-and-credits)

## What it does

- **Speaks French and English.** The conversation starts in French. Its first sentence of three words or more sets the language, and after that a request ("Speak English", "Parle-moi en français") changes it. A conversation first heard as English also switches to French at the first French sentence, unless you asked for English. Each language has its own voice and, if you want, its own personality.
- **Controls your home** through a Homey Pro on your network: lights, plugs, thermostats, heaters and blinds. It reads a sensor before it answers and never claims a change it did not make. Locks, alarms and doors can never be changed.
- **Plays music** on your Sonos speakers, from Spotify: "Play Chet Baker in my kitchen". It needs a Spotify account linked in the Sonos app, but no key.
- **Answers at once.** When the model starts an action it says a short acknowledgment ("Okay.") right away. It speaks again only for a reading or if something went wrong.
- **Lets you interrupt.** Talk over it and it stops. "Okay" or "hmm" while it speaks does not count as an interruption, but "stop" or "arrête" always does.
- **Remembers.** Every turn is saved as it ends and summarized after the call. Before each answer it recalls the 5 most relevant passages. "Forget the name of my cat" really forgets it.
- **Has a voice and a soul.** Clone any voice you have the right to use from a 10 to 20 second recording, and describe a character in a Markdown file.
- **Stays on your network.** The server refuses any request that does not come from your home network or your Tailscale tailnet.

## How it works

The **iPhone app** and the **Apple Watch app** are thin clients: a microphone, a speaker, and a sphere of points that moves with the agent's voice (on the iPhone, the transcript is one tap away). The **Mac** does everything else, inside one [Pipecat](https://github.com/pipecat-ai/pipecat) pipeline per call, with the models running locally on Apple Silicon.

![Architecture: the iPhone app sends a WebRTC offer to the Pipecat runner on the Mac, then streams microphone audio to the Pipecat pipeline; the Apple Watch uses HTTP. The pipeline calls Parakeet v3, llama.cpp (Gemma 4 26B with a draft model), Pocket TTS, long-term memory, the Homey Pro, the Sonos speakers and an online music search, and streams the spoken reply back.](docs/images/architecture.svg)

1. The app sends a **WebRTC offer** to `http://<your-mac>:7860/api/offer`. The Pipecat runner checks that the request comes from your network or tailnet, then starts a pipeline for the call.
2. Microphone audio streams to the Mac over **WebRTC** (peer to peer, no STUN or TURN server: same Wi-Fi or same tailnet).
3. The pipeline turns speech into text, decides when you have finished, builds the prompt (instructions, soul, device list, recalled memories), asks the language model, runs any Homey or Sonos action it calls, and speaks the answer.
4. The spoken reply and the live transcript stream back to the phone.

### The Apple Watch

The watch talks to the same pipeline, but not over WebRTC. watchOS allows a live connection (WebRTC, WebSocket) only during a phone-style call, and during a call the system's call screen covers the app ([Apple TN3135](https://developer.apple.com/documentation/technotes/tn3135-low-level-networking-on-watchos)). Plain HTTP is always allowed, so the watch app uses it, still full duplex:

- The watch posts its microphone (16 kHz, 16-bit) to `/watch/audio` ten times a second.
- The agent's voice comes back on one `GET /watch/stream` that stays open for the whole conversation.
- Turns and interruptions are the pipeline's, as on the phone: talk over the agent and it stops. The watch cancels its own echo (Apple's voice processing); the Mac raises the quiet watch microphone and makes the agent's voice louder for the small speaker.
- The watch needs the Mac's address on the home Wi-Fi (it cannot use Tailscale). You enter it once in the iPhone app's settings, which passes it to the watch.

## Where Pipecat fits

[Pipecat](https://github.com/pipecat-ai/pipecat) is the real-time voice framework that holds everything together. It moves **frames** (audio, text, control signals) through a chain of **processors**, and it solves the hard parts of a voice conversation: streaming audio both ways, voice activity detection, knowing when a turn ends, interruptions, and the conversation context. This project adds the processors that make it local, bilingual and personal.

![One voice turn: audio from the iPhone or Watch, Parakeet speech to text, language switch, Pipecat user turn with Silero VAD and Smart Turn, turn prompt with soul, devices and recalled memory, Gemma 4 26B with a draft model and Homey or Sonos tool calls, Pocket TTS with the voice chosen by the language switch, and audio out.](docs/images/pipeline.svg)

The pipeline, in the order frames flow (`mac/agent/bot.py`):

| # | Processor | From | What it does |
|---|---|---|---|
| 1 | `SmallWebRTCTransport.input()` | Pipecat | Receives the iPhone's microphone audio. |
| 2 | `LocalSTTService` | this repo, on Pipecat's STT base | Runs **Parakeet v3** on MLX: partial text every half second (for barge-in), final text 0.14 s after you stop. |
| 3 | `DropEcho` | this repo | Drops the agent's own voice when the phone's microphone hears it back, so it is not taken as your turn. |
| 4 | `LanguageSwitch` | this repo | Sets the conversation's language and, on a change, tells the TTS switcher to use the other voice. |
| 5 | `LLMContextAggregatorPair` (user side) | Pipecat | **Silero VAD** finds speech, **Smart Turn v3** (run locally) decides the turn is over; the stop-word rule decides what may interrupt. |
| 6 | `TurnPrompt` | this repo | Writes the system message (base instructions, soul, skills and device list, the language) and adds recalled memories to your words. The system message stays the same from turn to turn, so llama.cpp reuses what it has already read. |
| 7 | `AckLLM` | this repo, on Pipecat's `OpenAILLMService` | Streams from **Gemma 4 26B** on llama.cpp, with a small draft model for speed; makes the model call an action when you ask for one; speaks the acknowledgment as soon as a tool call starts. Pipecat runs the registered tools (Homey, music, memory). |
| 8 | `ServiceSwitcher` of `PocketTTSService` | Pipecat | One **Pocket TTS** per language with its cloned voice; the soul-aware version turns "..." into a short silence and strips stage directions. |
| 9 | `SmallWebRTCTransport.output()` | Pipecat | Streams the reply to the phone, and stops it at once on an interruption. |
| 10 | `HeardSpoken` + assistant aggregator | this repo + Pipecat | Remembers what was spoken (for the echo filter), adds the reply to the context, summarizes the context near 7,000 estimated tokens (about 11,000 real ones). |

For the watch, `WatchTransport` (`mac/agent/watch.py`) replaces the WebRTC transport at steps 1 and 9: a small custom transport on Pipecat's `BaseInputTransport` and `BaseOutputTransport`, so every other processor is the same. After step 9, `VoiceLevel` sends the voice's loudness to the phone, for its sphere.

Pipecat also provides the **runner** (the FastAPI server with `/api/offer` and a test page at `/client`) and the **iOS client** used by the iPhone app ([pipecat-client-ios-small-webrtc](https://github.com/pipecat-ai/pipecat-client-ios-small-webrtc)).

**Skills** plug into the pipeline through one small interface (`mac/agent/skill.py`): instructions for the prompt, tool schemas, and handlers registered on the LLM. Homey, music and memory are the first three; a new skill needs no change to the pipeline.

## The stack and why

Every part was chosen by benchmarks, first on an M1 Max and, for the current language model, on a Mac mini M6 with 32 GB, with real device names, real speech in both languages and real recordings to clone. The suite stays in `mac/bench/` so the choice can be checked again on new hardware or new models.

| Part | Choice | Why it won |
|---|---|---|
| Voice pipeline | [Pipecat](https://github.com/pipecat-ai/pipecat) 1.18 | Open source, local transports (SmallWebRTC), built-in VAD, Smart Turn, interruptions and an iOS client. |
| Language model | [Gemma 4 26B A4B](https://huggingface.co/SC117/gemma-4-26B-A4B-it-qat-heretic-GGUF) (4-bit, uncensored version) with a 250 MB [draft model](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF) on [llama.cpp](https://github.com/ggml-org/llama.cpp) | 102 of 107 test requests right, 0.41 s per action (0.57 s without the draft model). On the same test, [Gemma 4 E4B](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF) got 90 right at 0.73 s; it stays the choice for a 16 GB Mac. |
| Speech to text | [Parakeet v3](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v3) on MLX | 5% word errors in French, 5% in English, 13% in mixed speech (the next best: 12%, 12%, 36%). Text 0.14 s after speech ends, 4.2 GB. |
| Turn detection | [Silero VAD](https://github.com/snakers4/silero-vad) + [Smart Turn v3](https://github.com/pipecat-ai/smart-turn) | Both run locally inside Pipecat. |
| Text to speech | [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) | The fastest to first sound; clones a voice from seconds of audio with no training; French and English models. |
| Long-term memory | SQLite + [bge-m3](https://huggingface.co/BAAI/bge-m3) embeddings via [Ollama](https://ollama.com) | Recalled 22 of 24 facts and saves a conversation in 0.2 s. Mem0 recalled 21 of 24 at 26.6 s per conversation. |
| Home | [Homey Pro](https://homey.app) local Web API | The device list sits in the prompt and is refreshed every night at 3:30: listing the home on demand cost about 35 s per request. |
| Music | Sonos through [SoCo](https://github.com/SoCo/SoCo) | Plays Spotify with the account already linked in the Sonos app. |
| iPhone app | SwiftUI + [Pipecat iOS client](https://github.com/pipecat-ai/pipecat-client-ios) | Native audio, keeps talking with the screen locked. |

In a live test on the M1 Max with E4B and every part loaded, answers started 1.9 to 2.5 s after the end of speech, and a request to read a device took 4.8 s. The language model answers in 0.2 to 0.65 s and the voice starts in 0.1 to 0.3 s. Most of the rest is Smart Turn making sure you have finished.

## Get started

### What you need

- A Mac with Apple Silicon and a recent macOS. With Gemma 4 26B you need 32 GB of RAM: the whole Mac peaked at 29 GB in use, so don't run another large model beside it. With Gemma 4 E4B the models use about 12 GB together (an estimate), and 16 GB works.
- A [Homey Pro](https://homey.app) on the same network, if you want home control. Without one, the assistant still talks and remembers.
- An iPhone with iOS 17 or later, and Xcode on the Mac, for the app. You can try the agent from a browser first.
- Optional: [Tailscale](https://tailscale.com) on the Mac and the iPhone, to talk to it away from home.

### On the Mac

```sh
# 1. Tools
brew install uv llama.cpp ollama ffmpeg

# 2. Models: the language model, and the embeddings for memory
#    32 GB Mac: Gemma 4 26B and its draft model
uvx hf download SC117/gemma-4-26B-A4B-it-qat-heretic-GGUF gemma-4-26B-A4B-it-qat-heretic-UD-Q4_K_XL.gguf
uvx hf download unsloth/gemma-4-26B-A4B-it-qat-GGUF MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf
#    16 GB Mac: this one instead (start.sh uses the 26B when it finds it)
uvx hf download unsloth/gemma-4-E4B-it-GGUF gemma-4-E4B-it-Q4_K_M.gguf
brew services start ollama && ollama pull bge-m3

# 3. The agent
git clone https://github.com/jfgosselin/bonjour-hi-homey.git
cd bonjour-hi-homey/mac
uv sync
cp .env.example .env          # add your Homey address and API key, or leave it for no home control

# 4. Run: starts llama-server and the agent; Ctrl-C stops both
./agent/start.sh
```

The speech models download themselves on the first start. When the log says `Uvicorn running on http://0.0.0.0:7860`, open **http://localhost:7860/client** on the Mac, allow the microphone and say "Bonjour".

To keep it running, from login on and after a crash, run `sh install-service.sh` in `mac/`. Then allow **Bonjour-Hi** in **System Settings > Privacy & Security > Local Network**, so it can reach Homey and Sonos, and run the script again.

To find your Homey key: in the Homey web app, **Settings > API Keys > New API key**, with permission to read and control devices. `HOMEY_URL` is the Homey's local address, such as `http://192.168.1.50`.

### On the iPhone

```sh
brew install xcodegen
cd iphone && xcodegen generate && open VoiceAgent.xcodeproj
```

Set your signing team, run it on your iPhone, then enter the Mac's address in the app's settings (its local IP address, or its Tailscale name `<mac>.<tailnet>.ts.net`). The full steps, including installation from the command line and the 7-day limit of a free Apple account, are in [iphone/README.md](iphone/README.md).

For the Apple Watch: install the watch app (it comes with the iPhone app), then in the iPhone app's settings, under **Watch**, enter the Mac's address on your home network, such as `192.168.1.20`.

## Make it yours

Everything personal lives in `mac/data/` and `mac/.env`, which are in `.gitignore`. The repository only holds the templates.

| What | Where (never committed) | How to make it |
|---|---|---|
| A cloned voice per language | `mac/data/voices/<en\|fr>/<name>.wav` + `active.json` | `uv run python -m bench.voice add clip.mp3 --name narrator --lang en` → [Make a voice](docs/make-a-voice.md) |
| A personality per language | `mac/data/souls/<en\|fr>.md` | `cp templates/soul.example.md data/souls/en.md` → [Write a soul](docs/write-a-soul.md) |
| Your own base instructions | `mac/data/prompts/system.md` | Copy `bench/prompts/system.md` and edit it. Without the copy, the default is used. |
| Homey access | `mac/.env` | `cp .env.example .env` |
| Your device list | `mac/data/homey_devices.json` | Read from Homey at start and every night. Nothing to do. |
| Long-term memory | `mac/data/memory/` | Written by the agent. Delete the folder to start fresh. |
| A log of every exchange | `mac/data/interactions/` | Written by the agent, to find and fix its mistakes. It is never cleaned up: delete it when you like. |

Souls are read again on every turn, so you can edit one while you talk. Voices and the base instructions load at start: restart after a change.

## Project layout

```
bonjour-hi-homey/
├── mac/                        runs on the Mac
│   ├── agent/                  the voice agent
│   │   ├── bot.py              the Pipecat pipeline and the server entry point
│   │   ├── watch.py            the Apple Watch's way in: a Pipecat transport over HTTP
│   │   ├── voice_level.py      the agent's voice level, for the phone's sphere
│   │   ├── stt.py              Parakeet v3 as a Pipecat speech-to-text service
│   │   ├── turns.py            interruption rules and the echo filter
│   │   ├── soul.py             soul files and spoken-delivery cleanup
│   │   ├── skill.py            the interface every skill implements
│   │   ├── homey_skill.py      the Homey skill: device list, read, set
│   │   ├── music_skill.py      the music skill: Spotify on the Sonos speakers
│   │   ├── interaction_log.py  every exchange on disk, to find mistakes
│   │   ├── memory.py           long-term memory and the memory skill
│   │   └── start.sh            starts llama-server, then the agent
│   ├── bench/                  benchmark suite, and the voice tool (voice.py)
│   │   └── prompts/system.md   the default base instructions
│   ├── templates/              soul template
│   ├── tests/                  pytest suite
│   ├── install-service.sh      keeps the agent running with launchd
│   ├── .env.example
│   ├── pyproject.toml
│   └── data/                   (git-ignored) your voices, souls, prompt, device list, memory
├── iphone/                     runs on the iPhone
│   ├── VoiceAgent/             SwiftUI app: the sphere, mute, transcript, settings
│   ├── VoiceAgentWatch/        the Apple Watch app: the sphere, live over HTTP
│   ├── Shared/                 code and app icon used by both apps
│   ├── VoiceAgentTests/
│   └── project.yml             XcodeGen project (the .xcodeproj is generated)
├── docs/                       guides and diagrams
├── private/                    (git-ignored) plans, research notes and benchmark results
├── GLOSSARY.md                 the words used in the code and the docs
└── LICENSE
```

## Privacy and security

- **Your voice and your conversations never leave your network.** Homey and Sonos are reached on your own network. One thing goes online: when you ask for music, the words for what to play go to Deezer and ListenBrainz to find the Spotify tracks, and the Sonos then streams them from Spotify. The language model, speech recognition, speech synthesis, embeddings and memory all run locally.
- **Local network only.** The server listens on every interface but refuses any HTTP request that is not from a private address, the loopback or the Tailscale range, and any request whose `Origin` or `Host` is not this Mac (against DNS rebinding). WebRTC media ports open only after an accepted request.
- **The watch's audio is not encrypted.** The phone's WebRTC audio is encrypted; the watch's plain HTTP is not, so anyone on your home Wi-Fi could listen to a watch conversation.
- **No password.** Any device on your home network or tailnet can start a call. Keep this in mind on a shared network.
- **Limited home control.** The model may set lights, plugs, thermostats, heaters and blinds only. Every value is checked against the device's own capabilities before it is sent.
- **Your data stays out of git.** Voices, souls, prompts, the device list, memory and keys are in `.gitignore`, and so is every audio file.

## Re-evaluate the stack

New models come out every month. `mac/bench/` measures each part on your own Mac, with your own home and your own voice, so a swap is a measured decision:

| Module | Measures |
|---|---|
| `bench.llm` | Engines and models on home-control requests (right action, time per action, RAM) and conversation prompts. Candidates are in `bench/candidates.toml`. |
| `bench.stt` + `bench.record` | Speech recognizers on 60 sentences you read, in French, English and mixed speech. |
| `bench.tts` + `bench.rate` | Voice-cloning models on your voices, with a blind listening test. |
| `bench.memory_bench` | Memory stores on scripted conversations: facts recalled, time to save. |
| `bench.combined` | The chosen parts loaded together: RAM budget and response delay. |
| `bench.homey` | Reads your device list (`probe`) and provides the fake Homey used by the tests. |

Results are written to `private/benchmarks/`, which is not committed: it keeps the trail of each decision on your machine.

## Development

```sh
cd mac
uv run pytest -q        # 207 tests, no models or Homey needed
```

The tests use a fake Homey and fake models. Every tracked example uses invented device names. Before you commit, check that the diff holds no device names, recordings, transcripts or keys.

## License and credits

The code in this repository is under the [MIT License](LICENSE).

The models are downloaded at run time and are not part of this repository. Each has its own license:

| Model | License |
|---|---|
| Gemma 4 26B, its draft model and E4B | See the model cards ([26B](https://huggingface.co/SC117/gemma-4-26B-A4B-it-qat-heretic-GGUF), [draft](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF), [E4B](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF)) |
| Parakeet TDT 0.6B v3 | CC-BY-4.0 ([model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)) |
| Pocket TTS | Code MIT, weights CC-BY-4.0 ([model card](https://huggingface.co/kyutai/pocket-tts)) |
| Smart Turn v3 | BSD-2-Clause ([repository](https://github.com/pipecat-ai/smart-turn)) |
| Silero VAD | MIT ([repository](https://github.com/snakers4/silero-vad)) |
| bge-m3 | MIT ([model card](https://huggingface.co/BAAI/bge-m3)) |

Clone only voices you have the right to use, and follow the terms of the voice-cloning weights.

Built on [Pipecat](https://github.com/pipecat-ai/pipecat) by Daily, [llama.cpp](https://github.com/ggml-org/llama.cpp), [MLX](https://github.com/ml-explore/mlx) and [mlx-audio](https://github.com/Blaizzy/mlx-audio), [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) by Kyutai, [Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) by NVIDIA, [Gemma](https://ai.google.dev/gemma) by Google and [Ollama](https://ollama.com).
