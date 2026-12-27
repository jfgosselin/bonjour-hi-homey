import asyncio
import threading
from types import SimpleNamespace

import pytest
import requests

from agent import music_skill
from agent.music_skill import MusicSkill


class FakeSpeaker:
    def __init__(self, grouped=False):
        self.calls = []
        self.group = SimpleNamespace(members=[self, object()] if grouped else [self], coordinator=self)

    zone_group_state = SimpleNamespace(clear_cache=lambda: None)

    def unjoin(self):
        self.calls.append(("unjoin",))
        self.group.members = [self]

    def get_current_transport_info(self):
        return {"current_transport_state": "PLAYING"}

    def __getattr__(self, name):
        return lambda *a, **k: self.calls.append((name, *a))


@pytest.fixture
def catalog(monkeypatch):
    asked = []

    def get(url, params, **kw):
        asked.append(params["q"])
        rows = [{"artist": {"name": "Chet Baker"}, "album": {"title": "Chet"}, "title": t} for t in ("A", "B", "C")]
        return SimpleNamespace(json=lambda: {"data": rows if params["q"] != "zzz" else []})

    def post(url, json, **kw):
        return SimpleNamespace(json=lambda: [{"spotify_track_ids": ["id" + r["track_name"]]} if r["track_name"] != "B"
                                             else {"spotify_track_ids": []} for r in json])

    monkeypatch.setattr(music_skill.requests, "get", get)
    monkeypatch.setattr(music_skill.requests, "post", post)
    monkeypatch.setattr(music_skill, "ShareLinkPlugin", lambda speaker: SimpleNamespace(
        add_share_link_to_queue=lambda link: speaker.calls.append(("add", link))))
    return asked


def test_play_music_plays_at_once_in_the_room_named_in_french(catalog):
    # live test 2026-12-21: "Play Chet Baker in my Kitchen" got a question about which album
    kitchen = FakeSpeaker(grouped=True)
    skill = MusicSkill({"Kitchen": kitchen, "Living Room": FakeSpeaker()})
    result = asyncio.run(skill.play_music({"query": "Chet Baker", "room": "cuisine"}))
    assert result == {"ok": True, "room": "Kitchen", "playing": "Chet Baker"}
    for thread in threading.enumerate():  # the rest of the queue is added while it plays
        if thread is not threading.current_thread() and thread.daemon:
            thread.join(1)
    assert kitchen.calls == [("unjoin",), ("clear_queue",), ("add", "https://open.spotify.com/track/idA"),
                             ("play_from_queue", 0), ("add", "https://open.spotify.com/track/idC")]
    assert [t.name for t in skill.tools()] == ["play_music", "stop_music"]
    assert skill.tools()[0].properties["room"]["enum"] == ["Kitchen", "Living Room"]


@pytest.mark.parametrize("args", [{"query": "Chet Baker", "room": "garage"}, {"query": "x", "room": "Kitchen"},
                                  {"query": "zzz", "room": "Kitchen"}])
def test_play_music_errors_reach_the_model(catalog, args):
    kitchen = FakeSpeaker()
    assert "error" in asyncio.run(MusicSkill({"Kitchen": kitchen}).play_music(args))
    assert kitchen.calls == []


def test_a_catalog_that_does_not_answer_is_an_error(monkeypatch):
    def down(*a, **k):
        raise requests.ConnectionError()
    monkeypatch.setattr(music_skill.requests, "get", down)
    assert asyncio.run(MusicSkill({"Kitchen": FakeSpeaker()}).play_music({"query": "jazz", "room": "Kitchen"})) == {
        "error": "the music catalog did not answer"}


def test_stop_music_pauses_the_room_or_every_room():
    kitchen, salon = FakeSpeaker(), FakeSpeaker()
    skill = MusicSkill({"Kitchen": kitchen, "Living Room": salon})
    assert asyncio.run(skill.stop_music({"room": "Kitchen"}))["ok"]
    assert kitchen.calls == [("pause",)] and salon.calls == []
    assert asyncio.run(skill.stop_music({}))["rooms"] == ["Kitchen", "Living Room"]  # "arrête la musique"
    assert salon.calls == [("pause",)]
