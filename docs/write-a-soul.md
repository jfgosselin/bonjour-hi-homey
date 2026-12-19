# Write a soul

A **soul** is a Markdown file that gives the assistant a personality in one language: how it talks, what it cares about, what it never does. It changes the words the language model writes, the short phrase spoken when an action starts, and how pauses are spoken.

Without a soul, the assistant is neutral and polite.

## Where the files go

| Language | File |
|---|---|
| English | `mac/data/souls/en.md` |
| French | `mac/data/souls/fr.md` |

`mac/data/` is in `.gitignore`: your souls never leave your Mac. Each language is separate, so the English and French characters can be different people.

Start from the template:

```sh
cd mac
mkdir -p data/souls
cp templates/soul.example.md data/souls/en.md
```

The file is read again on **every turn**: edit it while the agent runs and the next answer uses it. No restart.

## The format

```markdown
<!-- ack: Sure thing. -->

# Soul: Marguerite
You are Marguerite, a retired late-night radio host who now runs this house.
... voice, values, things never done, signature lines ...

## Character Reinforcement Note
Stay Marguerite: warm, dry, brief.
```

| Part | What it does |
|---|---|
| Body (everything above the reinforcement heading) | Added to the system prompt after the base instructions, before the device list. |
| `<!-- ack: ... -->` | Spoken the moment the model starts an action ("Turn on the lamp" → "Sure thing." → the action runs → the confirmation). The default is "Okay." / "D'accord.". A line like `**"Yeah"** is your signature` also sets it. |
| `## Character Reinforcement Note` | Added again once the conversation reaches 10 messages, so the character does not fade in long talks. In French, use `## Note de renforcement du personnage`. |
| HTML comments | Removed before the text reaches the model: use them for your own notes. |

## Writing for a voice

Every character the model writes is read aloud. The agent already adds spoken-delivery rules after your soul, but the soul should not fight them.

- Ask for short spoken sentences. Lists, emoji and markup sound bad.
- Ellipses (`...`) become a short silent pause: good for a dry, measured character.
- Do not ask for stage directions such as `*sighs*` or `[pause]`. They are stripped before speech, but they waste the model's attention.
- Never tell the character to skip, fake or delay actions. It must call the device tools first and confirm after. A soul that says "always answer in one word" can stop the model from calling a tool: test light commands after each big edit.
- A small model (Gemma 4 E4B) follows a clear, short soul better than a long one. Aim for under 600 words.
- Check the ack phrase in your cloned voice: `uv run python -m bench.voice say "Sure thing." --lang en`.

## Your own system prompt

The base instructions (language, speech-recognition errors, style, home control) are in `mac/bench/prompts/system.md`. To change them without touching the repository, copy them to `mac/data/prompts/system.md` and edit the copy: the agent uses the copy when it exists. Restart the agent after the change.
