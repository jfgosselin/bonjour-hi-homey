import asyncio
import json
from datetime import datetime, time
from types import SimpleNamespace

import httpx
import pytest

from agent.homey_skill import HomeySkill, seconds_until

KEY = "secret-key-123"


def device(id, name, cls, zone="z1", **caps):
    return {"id": id, "name": name, "class": cls, "zone": zone, "driverId": "x", "settings": {"big": "x" * 500},
            "capabilitiesObj": {c: {"id": c, "value": v, "title": c, "lastUpdated": "2026-12-17"} for c, v in caps.items()}}


class FakeHomey:
    """The Homey Pro Web API: device and zone lists, one device, one capability write."""

    def __init__(self):
        self.zones = {"z1": {"id": "z1", "name": "Zone A"}, "z2": {"id": "z2", "name": "Zone B"},
                      "z3": {"id": "z3", "name": "Kitchen"}}
        self.devices = {d["id"]: d for d in [
            device("aaaa", "Lamp", "light", onoff=False, dim=0.5),
            device("bbbb", "Front door", "lock", "z2", locked=True, onoff=None),
            device("cccc", "Kettle plug", "socket", onoff=True, measure_power=None),
            device("dddd", "Speaker", "speaker", volume_set=0.2),
            device("k1", "Harbor Lights", "socket", "z3", onoff=False, dim=1.0),
            device("k2", "Pendant Lights", "socket", "z3", onoff=False),
            device("k3", "Aquarium Pump", "socket", "z3", onoff=True)]}
        self.down = False
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {KEY}"
        self.requests.append((request.method, request.url.path))
        if self.down:
            raise httpx.ConnectError("no route to host")
        path = request.url.path
        if path == "/api/manager/zones/zone":
            return httpx.Response(200, json=self.zones)
        if path == "/api/manager/devices/device":
            return httpx.Response(200, json=self.devices)
        parts = path.split("/")  # /api/manager/devices/device/<id>[/capability/<name>]
        if parts[5] not in self.devices:
            return httpx.Response(404, json={"error": "not found"})
        if request.method == "PUT":
            self.devices[parts[5]]["capabilitiesObj"][parts[7]]["value"] = json.loads(request.content)["value"]
            return httpx.Response(200, json={})
        return httpx.Response(200, json=self.devices[parts[5]])


@pytest.fixture
def homey(monkeypatch):
    fake, real_client = FakeHomey(), httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(fake), **kw))
    return fake


@pytest.fixture
def skill(homey, tmp_path):
    s = HomeySkill("http://homey.local", KEY, tmp_path / "devices.json")
    assert asyncio.run(s.refresh())
    homey.requests.clear()
    return s


def call(skill, name, **arguments):
    handlers, results = {}, []
    skill.register(SimpleNamespace(register_function=lambda n, h: handlers.setdefault(n, h)))

    async def result_callback(result, properties=None):
        results.append((result, properties))

    asyncio.run(handlers[name](SimpleNamespace(arguments=arguments, result_callback=result_callback)))
    result, properties = results[0]
    # a change that worked ends the turn (the ack was its answer); anything else goes back to the model
    assert (properties is not None and properties.run_llm is False) == (result.get("ok") is True)
    return result


def test_instructions_hold_the_device_list_with_short_ids_and_no_key(skill):
    text = skill.instructions()
    assert text.splitlines()[:3] == ["Devices", "[Zone A]", "d1 Lamp (light): onoff, dim"]
    assert "aaaa" not in text and KEY not in text
    # a lock or a speaker is not offered anything to set: the assistant may not control them
    assert "volume_set" not in text and next(l for l in text.splitlines() if "Front door" in l).endswith("(lock)")
    assert [t.name for t in skill.tools()] == ["get_device", "set_capability", "set_lights"]
    assert skill.tools()[-1].properties["zone"]["enum"] == ["Kitchen", "Zone A"]  # zones that have lights
    # live test 2026-12-18: "rouge" was refused, the model did not know red is light_hue 0
    assert "light_hue" in text.splitlines()[-1] and "red 0" in text.splitlines()[-1]


def test_get_device_is_read_live_and_trimmed(skill):
    assert call(skill, "get_device", device_id="d3") == {
        "name": "Kettle plug", "zone": "Zone A", "class": "socket", "capabilities": {"onoff": True}}
    assert "error" in call(skill, "get_device", device_id="d9")
    assert "error" in call(skill, "get_device", device_id=["d1"])


def test_an_id_sent_with_the_device_name_still_finds_the_device(skill, homey):
    # live test 2026-12-18: Gemma sent "d3 Garden Lamp" and was refused five times
    assert call(skill, "get_device", device_id="d3 Kettle plug")["name"] == "Kettle plug"
    assert call(skill, "set_capability", device_id="d1 Lamp", capability="onoff", value=True) == {"ok": True}
    assert "error" in call(skill, "get_device", device_id="Kettle plug")


def test_set_capability_parses_values_sent_as_text(skill, homey):
    assert call(skill, "set_capability", device_id="d1", capability="onoff", value="true") == {"ok": True}
    assert call(skill, "set_capability", device_id="d1", capability="dim", value="0.4") == {"ok": True}
    assert homey.devices["aaaa"]["capabilitiesObj"]["onoff"]["value"] is True
    assert homey.devices["aaaa"]["capabilitiesObj"]["dim"]["value"] == 0.4


@pytest.mark.parametrize("args", [
    {"device_id": "d2", "capability": "locked", "value": False},  # a lock: refused by class
    {"device_id": "d2", "capability": "onoff", "value": True},
    {"device_id": "d4", "capability": "volume_set", "value": 0.5},  # a speaker is not on the allow-list
    {"device_id": "d3", "capability": "measure_power", "value": 3},  # not a settable capability
    {"device_id": "d1", "capability": "dim", "value": 1.5},
    {"device_id": "d1", "capability": "dim", "value": True},
    {"device_id": "d1", "capability": "onoff", "value": "yes"},
    {"device_id": "d9", "capability": "onoff", "value": True},
])
def test_set_capability_refuses_before_any_request(skill, homey, args):
    result = call(skill, "set_capability", **args)
    assert set(result) == {"error"} and len(result["error"]) < 200
    assert homey.requests == []


def test_homey_errors_reach_the_llm_as_short_text_without_the_key(skill, homey):
    homey.down = True
    result = call(skill, "set_capability", device_id="d1", capability="onoff", value=True)
    assert "error" in result and KEY not in json.dumps(result)


def test_refresh_replaces_the_cache_only_when_the_list_changed(skill, homey, tmp_path):
    cache = tmp_path / "devices.json"
    before = cache.read_text()
    homey.devices["aaaa"]["capabilitiesObj"]["onoff"]["value"] = True  # a value is not a change of the list
    assert not asyncio.run(skill.refresh())
    assert cache.read_text() == before
    homey.devices = {"eeee": device("eeee", "Blind", "curtain", windowcoverings_set=0), **homey.devices}
    assert asyncio.run(skill.refresh())
    reloaded = HomeySkill("http://homey.local", KEY, cache)
    assert "d8 Blind (curtain): windowcoverings_set" in reloaded.instructions()
    assert "d1 Lamp (light)" in reloaded.instructions()  # known devices keep their short id
    assert KEY not in cache.read_text()


def test_a_manual_refresh_reaches_the_running_agent(skill, homey, tmp_path):
    homey.devices = {"eeee": device("eeee", "Blind", "curtain", windowcoverings_set=0), **homey.devices}
    assert asyncio.run(HomeySkill("http://homey.local", KEY, tmp_path / "devices.json").refresh())  # the command line
    assert "d8 Blind (curtain)" in skill.instructions()
    homey.devices = {"ffff": device("ffff", "Floor lamp", "light", onoff=False), **homey.devices}
    assert asyncio.run(skill.refresh())
    assert "d8 Blind (curtain)" in skill.instructions() and "d9 Floor lamp (light)" in skill.instructions()


def test_refresh_keeps_the_old_cache_when_homey_fails(skill, homey, tmp_path):
    before = (tmp_path / "devices.json").read_text()
    homey.down = True
    assert not asyncio.run(skill.refresh())
    homey.down, homey.devices = False, {}  # answered with nothing, as while it starts
    assert not asyncio.run(skill.refresh())
    assert (tmp_path / "devices.json").read_text() == before
    assert "d1 Lamp" in skill.instructions()


def test_daily_refresh_waits_for_the_next_0330():
    assert seconds_until(time(3, 30), datetime(2026, 12, 17, 3, 0)) == 30 * 60
    assert seconds_until(time(3, 30), datetime(2026, 12, 17, 3, 30)) == 24 * 3600
    assert seconds_until(time(3, 30), datetime(2026, 12, 17, 23, 30)) == 4 * 3600


@pytest.mark.parametrize("capability,value", [("target_temperature", 40), ("target_temperature", 2),
                                              ("target_temperature", float("nan")), ("dim", float("inf"))])
def test_set_capability_refuses_values_out_of_a_safe_range(homey, tmp_path, capability, value):
    homey.devices["eeee"] = device("eeee", "Thermostat", "thermostat", target_temperature=20.0, dim=0.5)
    s = HomeySkill("http://homey.local", KEY, tmp_path / "devices.json")
    asyncio.run(s.refresh())
    homey.requests.clear()
    target = next(d["id"] for d in s.devices if d["homey_id"] == "eeee")
    assert "error" in call(s, "set_capability", device_id=target, capability=capability, value=value)
    assert homey.requests == []


def test_set_lights_changes_every_light_of_the_room_named_in_french(skill, homey):
    # live test 2026-12-21: "lumière à 10 % dans la cuisine" got a question about which device, then API text
    result = call(skill, "set_lights", zone="cuisine", on=True, brightness=10)
    assert result == {"ok": True, "zone": "Kitchen", "lights": ["Harbor Lights", "Pendant Lights"]}
    caps = {k: homey.devices[k]["capabilitiesObj"] for k in ("k1", "k2", "k3")}
    assert caps["k1"]["onoff"]["value"] is True and caps["k1"]["dim"]["value"] == 0.1
    assert caps["k2"]["onoff"]["value"] is True
    assert ("PUT", "/api/manager/devices/device/k3/capability/onoff") not in homey.requests  # not a light
    assert call(skill, "set_lights", zone="Kitchn", on="false")["ok"]  # misheard name, value as text
    assert homey.devices["k1"]["capabilitiesObj"]["onoff"]["value"] is False


@pytest.mark.parametrize("args", [{"zone": "Zone B", "on": True}, {"zone": "nowhere", "on": True},
                                  {"zone": "Kitchen", "on": "maybe"}, {"zone": "Kitchen", "on": True, "brightness": 0},
                                  {"zone": "Kitchen", "on": True, "brightness": True}])
def test_set_lights_refuses_before_any_request(skill, homey, args):
    assert "error" in call(skill, "set_lights", **args)
    assert homey.requests == []


def test_a_misheard_light_name_is_found_by_its_sound_and_a_room_request_is_not(skill):
    def named(heard):
        return [d["name"] for d in skill.sounds_like(heard)]

    assert named("Turn on the harbor lights.") == ["Harbor Lights"]
    assert named("Mets les pendante lights à dix pour cent.") == ["Pendant Lights"]
    assert named("Turn off the pentant lights.") == ["Pendant Lights"]
    for heard in ("Turn on the kitchen lights.", "Allume la lumière de la cuisine.", "The harbor is dirty."):
        assert named(heard) == [], heard


def test_a_state_sent_as_the_capability_is_understood(skill, homey):
    assert call(skill, "set_capability", device_id="d3", capability="off", value=True) == {"ok": True}
    assert homey.devices["cccc"]["capabilitiesObj"]["onoff"]["value"] is False
