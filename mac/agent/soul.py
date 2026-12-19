"""Per-language persona ("soul") loaded from data/souls/<lang>.md and TTS delivery helpers.

A soul file shapes how the LLM writes replies, which short acknowledgment is spoken when an action starts,
and how spoken pauses/stage directions are handled before synthesis.
"""
import re
from dataclasses import dataclass
from pathlib import Path

SOULS_DIR = Path("data/souls")
REINFORCE_AT = 10  # non-system messages before injecting the reinforcement note
PAUSE_SECONDS = 0.4
SPOKEN_DELIVERY = {
    "en": (
        "Spoken delivery: every character you output is read aloud by TTS. "
        "Never write stage directions, actions, asterisks, or brackets (such as *pauses* or [beat]). "
        "Use short sentences, periods, and brief ellipses (...) for measured pauses. "
        "For any smart-home request or question about a device above, always call set_capability or get_device first "
        "and confirm only after the tool returns."
    ),
    "fr": (
        "Sortie vocale : chaque caractère est lu à voix haute par la synthèse vocale — "
        "n'écris jamais de didascalies, d'astérisques, de crochets ni de mise en forme. "
        "Rappel : pour toute action ou question sur un appareil ci-dessus, appelle d'abord set_capability ou "
        "get_device sans rien écrire avant la réponse de l'outil."
    ),
}

_REINFORCE_HEADING = re.compile(
    r"(?m)^##\s+(?:Character Reinforcement Note|Note de renforcement du personnage)\s*$"
)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_ACK_COMMENT = re.compile(r"<!--\s*ack:\s*([^>]+?)\s*-->", re.IGNORECASE)
_SIGNATURE_ACK = re.compile(r'\*\*"([^"\n]+)"\*\*\s+is your signature', re.IGNORECASE)
_BRACKET_DIRECTION = re.compile(r"\[[^\]\n]+\]")
_STAR_DIRECTION = re.compile(
    r"\*(?:a\s+|small\s+|brief\s+|short\s+|long\s+)?(?:pauses?|beats?|silence|sighs?|laughs?|chuckles?|"
    r"nods?|smiles?|clears\s+throat|soupirs?|soupire|rit|sourire)\*",
    re.IGNORECASE,
)
_BOLD_MARKUP = re.compile(r"\*\*([^*]+)\*\*")
_ITALIC_MARKUP = re.compile(r"\*([^*\n]+)\*")


@dataclass(frozen=True)
class Soul:
    body: str
    reinforcement: str = ""
    ack: str | None = None


def _extract_ack(text: str) -> str | None:
    match = _ACK_COMMENT.search(text) or _SIGNATURE_ACK.search(text)
    if not match:
        return None
    word = match.group(1).strip()
    if not word:
        return None
    return word if word[-1] in ".?!" else f"{word}."


def parse_soul(text: str) -> Soul:
    ack = _extract_ack(text)
    parts = _REINFORCE_HEADING.split(text, maxsplit=1)
    body = _HTML_COMMENT.sub("", parts[0]).strip()
    reinforcement = _HTML_COMMENT.sub("", parts[1]).strip() if len(parts) > 1 else ""
    return Soul(body=body, reinforcement=reinforcement, ack=ack)


def load_soul(language: str, root: Path = SOULS_DIR) -> Soul | None:
    path = Path(root) / f"{language}.md"
    if not path.is_file():
        return None
    soul = parse_soul(path.read_text())
    return soul if soul.body else None


def spoken_delivery(language: str) -> str:
    return SPOKEN_DELIVERY.get(language, SPOKEN_DELIVERY["en"])


def clean_spoken(text: str) -> tuple[str, bool]:
    """Prepare an LLM chunk for TTS: strip accidental stage directions/markup and detect pause-only chunks.

    Returns (cleaned_text, is_pause). When cleaned_text is empty and is_pause is True, the TTS service
    should emit a brief silent pause instead of feeding punctuation into the neural model.
    """
    had_pause = (
        "..." in text or "…" in text
        or bool(_BRACKET_DIRECTION.search(text))
        or bool(_STAR_DIRECTION.search(text))
    )
    cleaned = _BOLD_MARKUP.sub(r"\1", text)
    cleaned = _STAR_DIRECTION.sub(" ", cleaned)
    cleaned = _BRACKET_DIRECTION.sub(" ", cleaned)
    cleaned = _ITALIC_MARKUP.sub(r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not any(ch.isalnum() for ch in cleaned):
        return "", had_pause
    return cleaned, False
