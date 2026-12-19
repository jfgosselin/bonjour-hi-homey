"""The Homey skill's device list and two actions, the client for the Homey Pro's Web API, and a fake Homey.

The fake runs the same two actions on a snapshot of devices, so benchmark runs never
switch a real device.
"""
import argparse
import copy
import json
import os
import time
from collections import Counter
from pathlib import Path

import httpx

ACTIONS = json.loads(Path(__file__).with_name("homey_actions.json").read_text())
SNAPSHOT = Path("data/homey_devices.json")
SETTABLE = {"onoff", "dim", "target_temperature", "windowcoverings_set", "light_temperature", "light_hue",
            "light_saturation", "volume_set"}  # never "locked"
TOGGLE_CLASSES = {"light", "socket"}  # the toggle command never touches a lock, an alarm or a door


def slim(device: dict, zones: dict[str, str] | None = None) -> dict:
    """Keep only what a model needs: id, name, zone name, class and current capability values."""
    zone = device.get("zoneName") or (zones or {}).get(device.get("zone"), device.get("zone") or "")
    return {"id": device["id"], "name": device["name"].strip(), "zone": zone, "class": device.get("class", ""),
            "capabilities": {k: v.get("value") for k, v in (device.get("capabilitiesObj") or {}).items()}}


def _kind(value):
    if isinstance(value, bool):
        return "true or false"
    if isinstance(value, (int, float)):
        return "a number"
    return "a string"


def short_ids(devices: list[dict]) -> list[dict]:
    """Replace Homey's 36-character ids by d1, d2, ...: one Homey id costs a model 33 tokens."""
    return [{**d, "id": f"d{n}"} for n, d in enumerate(devices, 1)]


def device_list(devices: list[dict]) -> str:
    """The text the model gets in its instructions: each device by zone, with the capabilities it may set.

    No current values: those are read live with get_device, so the list only changes when a device
    is added, renamed or moved. Buttons and devices with nothing to read or set are left out.
    """
    zones = {}
    for d in devices:
        if all(c.startswith("button") for c in d["capabilities"]):
            continue
        can_set = ", ".join(c for c in d["capabilities"] if c in SETTABLE)
        zones.setdefault(d["zone"], []).append(f'{d["id"]} {d["name"]} ({d["class"]})' + (f": {can_set}" if can_set else ""))
    return "\n".join(f"[{zone}]\n" + "\n".join(lines) for zone, lines in zones.items())


def _from_text(value):
    """Some engines send true or 0.4 as text; read it as the value it spells. Other text is kept."""
    try:
        read = json.loads(value.lower())
    except json.JSONDecodeError:
        return value
    return read if isinstance(read, (bool, int, float)) else value


class FakeHomey:
    def __init__(self, devices: list[dict]):
        self.devices = {d["id"]: d for d in copy.deepcopy(devices)}
        self.sets: list[tuple] = []
        self.calls: list[tuple] = []

    def call(self, name: str, arguments: str) -> str:
        """Run one action. Returns a JSON string; bad input gives {"error": ...} and never raises."""
        try:
            args = json.loads(arguments) if arguments and arguments.strip() else {}
        except json.JSONDecodeError as e:
            args = None
            result = {"error": f"arguments are not valid JSON: {e.msg}"}
        if args is not None and not isinstance(args, dict):
            args, result = None, {"error": "arguments must be a JSON object"}
        self.calls.append((name, args))
        if args is not None:
            result = self._run(name, args)
        return json.dumps(result, ensure_ascii=False)

    def _run(self, name: str, args: dict):
        if name not in ("get_device", "set_capability"):
            return {"error": f"unknown action {name!r}; use get_device or set_capability"}
        device_id, capability = args.get("device_id"), args.get("capability")
        device = self.devices.get(device_id) if isinstance(device_id, str) else None  # a model can send a list or an object
        if device is None:
            return {"error": f"unknown device_id {args.get('device_id')!r}; use an id from the device list"}
        if name == "get_device":
            return device
        if not isinstance(capability, str) or capability not in device["capabilities"]:
            return {"error": f"device has no capability {capability!r}; it has {list(device['capabilities'])}"}
        if "value" not in args:
            return {"error": "value is required"}
        current, value = device["capabilities"][capability], args["value"]
        if isinstance(value, str) and not isinstance(current, str):
            value = _from_text(value)
        if current is not None and _kind(current) != _kind(value):
            return {"error": f"{capability} takes {_kind(current)}"}
        device["capabilities"][capability] = value
        self.sets.append((device["id"], capability, value))
        return {"ok": True}


class Homey:
    """The Homey Pro's own Web API on the local network, with an API key."""

    def __init__(self, url: str, key: str):
        self.http = httpx.Client(base_url=url.rstrip("/"), headers={"Authorization": f"Bearer {key}"}, timeout=15)

    def devices(self) -> list[dict]:
        zones = {z["id"]: z["name"] for z in self._get("/api/manager/zones/zone").values()}
        return [slim(d, zones) for d in self._get("/api/manager/devices/device").values()]

    def set(self, device_id: str, capability: str, value) -> None:
        r = self.http.put(f"/api/manager/devices/device/{device_id}/capability/{capability}", json={"value": value})
        r.raise_for_status()

    def _get(self, path: str) -> dict:
        r = self.http.get(path)
        r.raise_for_status()
        return r.json()


def toggle(homey, devices: list[dict], name: str, pause_s: float = 2.0) -> bool:
    """Flip one light or plug, wait, then put it back as it was. Returns the state it was in."""
    matches = [d for d in devices if d["name"].casefold() == name.casefold()]
    if len(matches) != 1:
        raise ValueError(f"{len(matches)} devices are named {name!r}; give one exact name.")
    device = matches[0]
    if device["class"] not in TOGGLE_CLASSES or "onoff" not in device["capabilities"]:
        raise ValueError(f"{name!r} is a {device['class']!r}; toggle only switches lights and plugs.")
    was_on = bool(device["capabilities"]["onoff"])
    try:
        homey.set(device["id"], "onoff", not was_on)
        time.sleep(pause_s)
    finally:  # also after a failure: the device must not stay flipped
        homey.set(device["id"], "onoff", was_on)
    return was_on


def main():
    ap = argparse.ArgumentParser(description="Homey check: save the device snapshot, or flip one device and put it back.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe")
    sub.add_parser("toggle").add_argument("name")
    a = ap.parse_args()
    url, key = os.environ.get("HOMEY_URL"), os.environ.get("HOMEY_API_KEY")
    if not url or not key:
        raise SystemExit("Set HOMEY_URL and HOMEY_API_KEY in .env and run with: uv run --env-file .env ...")
    homey = Homey(url, key)
    try:
        devices = homey.devices()
    except httpx.HTTPError as e:  # the key is in a header, never in this message
        raise SystemExit(f"Homey did not answer: {e}")
    if a.cmd == "probe":
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(json.dumps(short_ids(devices), ensure_ascii=False, indent=1))
        print(f"{len(devices)} devices saved to {SNAPSHOT}")
        for cls, n in Counter(d["class"] for d in devices).most_common():
            print(f"  {cls or '(no class)'}: {n}")
        return
    try:
        was_on = toggle(homey, devices, a.name)
    except ValueError as e:
        raise SystemExit(str(e))
    except httpx.HTTPError as e:
        raise SystemExit(f"Homey refused the command: {e}")
    print(f"{a.name}: switched {'off' if was_on else 'on'}, then back {'on' if was_on else 'off'}.")


if __name__ == "__main__":
    main()
