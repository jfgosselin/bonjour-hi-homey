"""The music skill: "Play Chet Baker in my kitchen" plays it at once on that room's Sonos, from Spotify.

No Spotify key is needed: Deezer's public search finds the tracks, ListenBrainz gives their Spotify ids, and the
Sonos plays them with the Spotify account linked in the Sonos app (as the kiosk's music remote does).
"""
import asyncio
import difflib
import threading
import time

import requests
import soco
from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from soco.exceptions import SoCoException
from soco.plugins.sharelink import ShareLinkPlugin

from agent.homey_skill import HomeySkill, _plain

SEARCH = "https://api.deezer.com/search"
SPOTIFY_IDS = "https://labs.api.listenbrainz.org/spotify-id-from-metadata/json"
HEADERS = {"User-Agent": "BonjourHi/1.0 (home voice assistant)"}
ROOM_WORDS = {"cuisine": "kitchen", "salon": "living room", "chambre": "bedroom"}
TRACKS = 10


def spotify_tracks(query: str) -> list[str]:
    """Spotify track ids for what the user asked: an artist, an album or a song, the best known first."""
    rows = requests.get(SEARCH, params={"q": query, "limit": TRACKS}, headers=HEADERS, timeout=4).json().get("data", [])
    if not rows:
        return []
    named = [{"artist_name": r["artist"]["name"], "release_name": r["album"]["title"], "track_name": r["title"]}
             for r in rows]
    found = requests.post(SPOTIFY_IDS, json=named, headers=HEADERS, timeout=6).json()
    return list(dict.fromkeys(row["spotify_track_ids"][0] for row in found if row.get("spotify_track_ids")))


def _wait(check, seconds: float = 3.0) -> bool:
    for _ in range(int(seconds / 0.25)):
        if check():
            return True
        time.sleep(0.25)
    return False


def play_tracks(speaker, ids: list[str]) -> None:
    """Only this room plays, its queue replaced; the first track starts before the others are added."""
    if len(speaker.group.members) > 1:
        speaker.unjoin()
        # just after leaving a group the speaker ignores play (measured 2026-12-21); the kiosk waits the same way
        def alone():
            speaker.zone_group_state.clear_cache()
            return len(speaker.group.members) == 1
        if not _wait(alone):
            raise SoCoException("the speaker did not leave its group")
    speaker.clear_queue()
    share = ShareLinkPlugin(speaker)
    share.add_share_link_to_queue(f"https://open.spotify.com/track/{ids[0]}")
    playing = lambda: speaker.get_current_transport_info()["current_transport_state"] == "PLAYING"
    speaker.play_from_queue(0)
    if not _wait(playing, 1.5):  # the first play after leaving a group is often ignored: ask again
        speaker.play_from_queue(0)
        if not _wait(playing):
            raise SoCoException("the speaker did not start playing")
    threading.Thread(target=_add_rest, args=(share, ids[1:]), daemon=True).start()  # 0.7 s each while it plays


def _add_rest(share, ids: list[str]) -> None:
    try:
        for uid in ids:
            share.add_share_link_to_queue(f"https://open.spotify.com/track/{uid}")
    except (SoCoException, requests.RequestException, OSError) as e:
        logger.warning(f"Sonos queue not filled: {type(e).__name__}")


class MusicSkill:
    name = "music"

    def __init__(self, players: dict | None = None):
        if players is None:
            players = {p.player_name: p for p in soco.discover(timeout=3) or ()}
        self.players = players

    def instructions(self) -> str:
        return f"Music plays on the Sonos speakers of these rooms: {', '.join(sorted(self.players))}."

    def tools(self) -> list[FunctionSchema]:
        room = {"type": "string", "enum": sorted(self.players)}
        return [FunctionSchema("play_music", "Play music from Spotify in a room at once. Use it for 'play Chet Baker "
                               "in the kitchen' or 'mets du jazz au salon'; never ask which album or song.",
                               {"query": {"type": "string", "description": "What to play, as the user said it"},
                                "room": room}, ["query", "room"]),
                FunctionSchema("stop_music", "Stop the music, only when asked to stop it; without a room, everywhere. "
                               "When the user says no music is playing, use play_music again.", {"room": room}, [])]

    def register(self, llm) -> None:
        for name, run in (("play_music", self.play_music), ("stop_music", self.stop_music)):
            # not cancel_on_interruption=False: Pipecat then adds async-tool rules to the prompt, which breaks the
            # engine's cache (8 s first answer). Speaking over it cancels only the wait: the Sonos thread still plays.
            llm.register_function(name, HomeySkill._handler(run))

    def _room(self, name) -> str | None:
        rooms = {_plain(r): r for r in self.players}
        said = _plain(name) if isinstance(name, str) else ""
        said = ROOM_WORDS.get(said, said)
        close = difflib.get_close_matches(said, rooms, n=1, cutoff=0.6)
        return rooms.get(said) or (rooms[close[0]] if close else None)

    async def play_music(self, args: dict) -> dict:
        room, query = self._room(args.get("room")), args.get("query")
        if room is None:
            return {"error": f"no Sonos in {args.get('room')!r}; rooms: {sorted(self.players)}"}
        if not isinstance(query, str) or not 2 <= len(query.strip()) <= 100:
            return {"error": "query takes what to play, 2 to 100 characters"}
        try:
            ids = await asyncio.to_thread(spotify_tracks, query.strip())
        except (requests.RequestException, ValueError, KeyError) as e:
            logger.warning(f"music search failed: {type(e).__name__}")
            return {"error": "the music catalog did not answer"}
        if not ids:
            return {"error": f"nothing found for {query!r}"}
        try:
            await asyncio.to_thread(play_tracks, self.players[room], ids)
        except (SoCoException, requests.RequestException, OSError) as e:
            logger.warning(f"Sonos {room} did not play: {type(e).__name__}: {e}")
            return {"error": f"the {room} speaker did not play it"}
        return {"ok": True, "room": room, "playing": query}

    async def stop_music(self, args: dict) -> dict:
        rooms = [self._room(args["room"])] if args.get("room") else list(self.players)
        if None in rooms:
            return {"error": f"no Sonos in {args.get('room')!r}; rooms: {sorted(self.players)}"}
        try:
            for room in rooms:
                await asyncio.to_thread(lambda: self.players[room].group.coordinator.pause())
        except (SoCoException, requests.RequestException, OSError) as e:
            logger.warning(f"Sonos {room} did not stop: {type(e).__name__}")
            return {"error": f"the {room} speaker did not answer"}
        return {"ok": True, "rooms": rooms}
