"""The Homey skill (spec 8.5): device list in the instructions, read one device, set one value, set a room's lights.

The cache holds bench.homey.slim devices with a short id (d1, d2, ...) and their Homey id. Short ids stay
the same across refreshes, so a list already in a conversation's instructions still points at the right device.
Manual refresh: uv run --env-file .env python -m agent.homey_skill refresh
"""
import asyncio
import difflib
import json
import os
import re
import sys
import unicodedata
from datetime import datetime, time, timedelta
from pathlib import Path

import httpx
from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import FunctionCallResultProperties

from bench.homey import ACTIONS, SETTABLE, Homey, _from_text, device_list, slim

ALLOWED_CLASSES = {"light", "socket", "thermostat", "heater", "blinds", "curtain", "windowcoverings"}  # never a lock, alarm or door
FROM_0_TO_1 = {"dim", "windowcoverings_set", "volume_set", "light_temperature", "light_hue", "light_saturation"}
REFRESH_AT = time(3, 30)
TEMPERATURE = (5, 30)  # a misheard number must not heat the house to 40 degrees; NaN fails both comparisons
LIGHT_NAME = re.compile(r"light|ligth|lamp|lumiere|eclairage", re.IGNORECASE)  # on plain names: see _plain
SMALL_WORDS = {"de", "la", "le", "les", "du", "d", "l", "et", "the", "and", "of", "a", "to"}
# French room names for the English zones; a zone not listed here is matched by its sound (difflib)
ZONE_WORDS = {"cuisine": "kitchen", "salon": "living room", "bureau": "office", "chambre": "master bedroom",
              "chambre des maitres": "master bedroom", "entree": "entrance", "couloir": "hallway", "corridor": "hallway",
              "salle a manger": "dining room", "dining room": "dining room", "jardin": "garden", "cinema": "cinema",
              "buanderie": "laundry room", "garde-manger": "pantry", "salle de bain": "bathroom",
              "entree arriere": "back entrance", "garage": "garage", "studio": "studio"}


def seconds_until(at: time, now: datetime) -> float:
    target = now.replace(hour=at.hour, minute=at.minute, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return (target - now).total_seconds()


def _shape(devices: list[dict]) -> list[tuple]:
    """What the list is made of; current values are left out, they are read live."""
    return [(d["id"], d.get("homey_id"), d["name"], d["zone"], d["class"], list(d["capabilities"])) for d in devices]


def _plain(text: str) -> str:
    """Lower case, no accents: "Lumière" and "lumiere" are the same word."""
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold()) if not unicodedata.combining(c)).strip()


class HomeySkill:
    name = "homey"

    def __init__(self, url: str, key: str, cache: Path = Path("data/homey_devices.json")):
        self.homey = Homey(url, key)  # the key lives only in this client's headers
        self.cache = Path(cache)
        self.devices, self._read_at = [], None
        self._load()

    def _load(self) -> None:
        """The cache as it is on disk, so a manual refresh from the command line reaches a running agent."""
        if self.cache.exists() and (changed := self.cache.stat().st_mtime_ns) != self._read_at:
            self.devices, self._read_at = json.loads(self.cache.read_text()), changed

    def instructions(self) -> str:
        self._load()
        # a device the assistant may not control is listed with nothing to set
        return "Devices\n" + device_list([d if d["class"] in ALLOWED_CLASSES else
                                           {**d, "capabilities": [c for c in d["capabilities"] if c not in SETTABLE]}
                                           for d in self.devices]) + (
            "\nA color is light_hue (red 0, orange 0.08, yellow 0.17, green 0.33, cyan 0.5, blue 0.67, purple 0.78, "
            "pink 0.9) with light_saturation 1; white is light_saturation 0.")

    def tools(self) -> list[FunctionSchema]:
        self._load()
        zones = sorted({d["zone"] for d in self.devices if self._lights(d["zone"])})
        return [FunctionSchema(a["function"]["name"], a["function"]["description"],
                               a["function"]["parameters"]["properties"], a["function"]["parameters"]["required"])
                for a in ACTIONS] + [FunctionSchema(
            "set_lights", "Switch on, switch off or dim every light of one room at once. Use it for any request about "
            "a room's lights, such as 'turn on the kitchen light' or 'lumière à 10 % dans la cuisine'.",
            {"zone": {"type": "string", "enum": zones, "description": "The room, as named in the device list"},
             "on": {"type": "boolean", "description": "false to switch the lights off"},
             "brightness": {"type": "integer", "minimum": 1, "maximum": 100,
                            "description": "Percent, only when the user gives one"}},
            ["zone", "on"])]

    def register(self, llm) -> None:
        for name, run in (("get_device", self.get_device), ("set_capability", self.set_capability),
                          ("set_lights", self.set_lights)):
            llm.register_function(name, self._handler(run))

    @staticmethod
    def _handler(run):
        async def handler(params) -> None:
            result = await run(dict(params.arguments))
            # A change that worked needs no second model call: the ack was spoken when the call started.
            # shortcut: a read asked in the same answer as a change can be left unanswered if the change ends last;
            # check has_pending_siblings in Pipecat if users mix the two.
            done = result.get("ok") is True
            await params.result_callback(result, properties=FunctionCallResultProperties(run_llm=False) if done else None)
        return handler

    def _lights(self, zone: str) -> list[dict]:
        return [d for d in self.devices if d["zone"] == zone and "homey_id" in d and "onoff" in d["capabilities"]
                and d["class"] in ALLOWED_CLASSES and (d["class"] == "light" or LIGHT_NAME.search(_plain(d["name"])))]

    def _zone(self, name) -> str | None:
        zones = {_plain(d["zone"]): d["zone"] for d in self.devices}
        said = _plain(name) if isinstance(name, str) else ""
        said = ZONE_WORDS.get(said, said)
        close = difflib.get_close_matches(said, zones, n=1, cutoff=0.6)
        return zones.get(said) or (zones[close[0]] if close else None)

    async def set_lights(self, args: dict) -> dict:
        self._load()
        zone, on, brightness = self._zone(args.get("zone")), args.get("on"), args.get("brightness")
        if isinstance(on, str):
            on = _from_text(on)
        if zone is None or not self._lights(zone):
            return {"error": f"no lights in zone {args.get('zone')!r}; zones with lights: "
                             f"{sorted({d['zone'] for d in self.devices if self._lights(d['zone'])})}"}
        if not isinstance(on, bool):
            return {"error": "on takes true or false"}
        if brightness is not None and (isinstance(brightness, bool) or not isinstance(brightness, (int, float))
                                       or not 1 <= brightness <= 100):
            return {"error": "brightness takes a percent from 1 to 100"}

        async def one(device) -> dict | None:
            _, error = await self._ask(self.homey.set, device["homey_id"], "onoff", on)
            if not error and on and brightness is not None and "dim" in device["capabilities"]:
                _, error = await self._ask(self.homey.set, device["homey_id"], "dim", brightness / 100)
            return error

        lights = self._lights(zone)
        errors = await asyncio.gather(*(one(d) for d in lights))
        failed = [d["name"] for d, e in zip(lights, errors) if e]
        if failed:
            return {"error": f"these lights did not change: {failed}"}
        return {"ok": True, "zone": zone, "lights": [d["name"] for d in lights]}

    def sounds_like(self, heard: str) -> list[dict]:
        """The lights whose names sound like the user's words, such as "pentant lights" for "Pendant Lights"."""
        self._load()
        if not LIGHT_NAME.search(_plain(heard)):
            return []

        def bare(text: str) -> list[str]:  # "Éclairage du piano" -> piano
            return [w for w in re.findall(r"[a-z0-9]+", _plain(text)) if not LIGHT_NAME.match(w) and w not in SMALL_WORDS]

        words = bare(heard)

        def closeness(name: str, first_letter: bool = False) -> float:
            size = len(name.split())
            spoken = (" ".join(words[i:i + size]) for i in range(len(words) - size + 1))
            return max((difflib.SequenceMatcher(None, name, s).ratio() for s in spoken
                        if not first_letter or s[0] == name[0]), default=0)

        names = {}
        for d in (d for zone in {d["zone"] for d in self.devices} for d in self._lights(zone)):
            name, zone = " ".join(bare(d["name"])), _plain(d["zone"])
            if len(name) >= 4 and not (name in zone and closeness(zone) >= 0.8):  # "the kitchen lights": the room
                names[d["id"]] = (name, d)
        rooms = {_plain(d["zone"]) for d in self.devices} | set(ZONE_WORDS)
        close = [d for name, d in names.values() if closeness(name) >= 0.8]
        if not close and not any(closeness(room) >= 0.8 for room in rooms):
            close = [d for name, d in names.values() if closeness(name, first_letter=True) >= 0.7]
        return close[:3]

    def _find(self, device_id) -> dict | None:
        self._load()
        if isinstance(device_id, str):
            device_id = (device_id.split() or [""])[0]  # the model sometimes sends "d3 Garden Lamp"
        # a cache from before this skill has no Homey ids: its devices are unknown until the first refresh
        return next((d for d in self.devices if d["id"] == device_id and "homey_id" in d), None)

    async def _ask(self, request, *args) -> tuple:
        """Run one Homey request in a thread: (its result, None), or (None, an error the LLM can read)."""
        try:
            return await asyncio.to_thread(request, *args), None
        except httpx.HTTPStatusError as e:
            return None, {"error": f"Homey refused the request ({e.response.status_code})"}
        except httpx.HTTPError as e:
            logger.warning(f"Homey did not answer: {type(e).__name__}")
            return None, {"error": "Homey did not answer"}

    async def get_device(self, args: dict) -> dict:
        device = self._find(args.get("device_id"))
        if device is None:
            return {"error": f"unknown device_id {args.get('device_id')!r}; use an id from the device list"}
        raw, error = await self._ask(self.homey._get, f"/api/manager/devices/device/{device['homey_id']}")
        if error:
            return error
        read = slim(raw)
        return {"name": read["name"], "zone": device["zone"], "class": read["class"],
                "capabilities": {k: v for k, v in read["capabilities"].items() if v is not None}}

    async def set_capability(self, args: dict) -> dict:
        device, capability, value = self._find(args.get("device_id")), args.get("capability"), args.get("value")
        if capability in ("on", "off"):  # the model sometimes names the state
            capability, value = "onoff", capability == "on"
        if device is None:
            return {"error": f"unknown device_id {args.get('device_id')!r}; use an id from the device list"}
        if device["class"] not in ALLOWED_CLASSES:
            return {"error": f"{device['id']} is a {device['class']}: this assistant may not control it"}
        settable = [c for c in device["capabilities"] if c in SETTABLE]
        if capability not in settable:
            return {"error": f"{capability!r} cannot be set on {device['id']}; it can set {settable}"}
        if isinstance(value, str):
            value = _from_text(value)
        if capability == "onoff" and not isinstance(value, bool):
            return {"error": "onoff takes true or false"}
        if capability != "onoff" and (isinstance(value, bool) or not isinstance(value, (int, float))):
            return {"error": f"{capability} takes a number"}
        if capability in FROM_0_TO_1 and not 0 <= value <= 1:
            return {"error": f"{capability} takes a number from 0 to 1"}
        if capability == "target_temperature" and not TEMPERATURE[0] <= value <= TEMPERATURE[1]:
            return {"error": f"target_temperature takes {TEMPERATURE[0]} to {TEMPERATURE[1]} degrees Celsius"}
        _, error = await self._ask(self.homey.set, device["homey_id"], capability, value)
        return error or {"ok": True}

    async def refresh(self) -> bool:
        self._load()  # short ids a manual refresh gave out are kept
        try:
            fresh = await asyncio.to_thread(self.homey.devices)
            if not fresh:
                raise ValueError("Homey listed no devices")
        except Exception as e:  # Homey down or an odd answer: keep the old cache
            logger.warning(f"Homey device list not refreshed, cache kept: {type(e).__name__}")
            return False
        known = {d["homey_id"]: d["id"] for d in self.devices if "homey_id" in d}
        last = max((int(i[1:]) for i in known.values()), default=0)
        for d in fresh:
            if d["id"] not in known:
                last += 1
                known[d["id"]] = f"d{last}"
        devices = sorted(({**d, "id": known[d["id"]], "homey_id": d["id"]} for d in fresh), key=lambda d: int(d["id"][1:]))
        if _shape(devices) == _shape(self.devices):
            return False
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(devices, ensure_ascii=False, indent=1))
        os.replace(tmp, self.cache)
        self.devices, self._read_at = devices, self.cache.stat().st_mtime_ns
        logger.info(f"Homey device list changed: {len(devices)} devices")
        return True



if __name__ == "__main__":
    url, key = os.environ.get("HOMEY_URL"), os.environ.get("HOMEY_API_KEY")
    if sys.argv[1:] != ["refresh"] or not url or not key:
        raise SystemExit("Usage, with HOMEY_URL and HOMEY_API_KEY in .env: "
                         "uv run --env-file .env python -m agent.homey_skill refresh")
    skill = HomeySkill(url, key)
    changed = asyncio.run(skill.refresh())
    print(f"{len(skill.devices)} devices in {skill.cache}: {'updated' if changed else 'unchanged'}")
