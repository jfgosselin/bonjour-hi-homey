import json

import pytest

from bench.homey import ACTIONS, FakeHomey, device_list, short_ids, slim, toggle

DEVICES = [{"id": "d1", "name": "Lampe Salon", "zone": "Salon", "class": "light",
            "capabilities": {"onoff": False, "dim": 0.5}},
           {"id": "d2", "name": "Thermostat", "zone": "Chambre", "class": "thermostat",
            "capabilities": {"target_temperature": 20}}]


def test_get_and_set():
    h = FakeHomey(DEVICES)
    assert json.loads(h.call("set_capability", '{"device_id": "d1", "capability": "onoff", "value": true}')) == {"ok": True}
    assert json.loads(h.call("get_device", '{"device_id": "d1"}'))["capabilities"]["onoff"] is True
    assert h.sets == [("d1", "onoff", True)]
    assert [name for name, _ in h.calls] == ["set_capability", "get_device"]


def test_device_list_names_each_device_by_zone_with_what_can_be_set():
    extra = [{"id": "d3", "name": "Front Lock", "zone": "Salon", "class": "lock", "capabilities": {"locked": True, "measure_battery": 90}},
             {"id": "d4", "name": "Remote", "zone": "Salon", "class": "button", "capabilities": {"button": None}}]
    assert device_list(DEVICES + extra) == ("[Salon]\nd1 Lampe Salon (light): onoff, dim\nd3 Front Lock (lock)\n"
                                            "[Chambre]\nd2 Thermostat (thermostat): target_temperature")


def test_bad_input_returns_error_and_does_not_raise():  # Review Focus 1
    h = FakeHomey(DEVICES)
    for name, args in [("set_capability", '{"device_id": "d1", "value": tr'),
                       ("open_garage", "{}"),
                       ("get_device", '{"device_id": "nope"}'),
                       ("get_device", "[1, 2]"),
                       ("get_device", '{"device_id": ["d1"]}'),
                       ("set_capability", '{"device_id": {"id": "d1"}, "capability": "onoff", "value": true}'),
                       ("set_capability", '{"device_id": "d1", "capability": ["onoff"], "value": true}'),
                       ("set_capability", '{"device_id": "d1", "capability": "volume", "value": 1}'),
                       ("set_capability", '{"device_id": "d1", "capability": "onoff", "value": "on"}'),
                       ("set_capability", '{"device_id": "d2", "capability": "target_temperature", "value": true}')]:
        assert "error" in json.loads(h.call(name, args)), (name, args)
    assert h.sets == []


def test_fake_does_not_change_the_snapshot_it_was_given():
    h = FakeHomey(DEVICES)
    h.call("set_capability", '{"device_id": "d1", "capability": "dim", "value": 1}')
    assert DEVICES[0]["capabilities"]["dim"] == 0.5


def test_slim_keeps_only_what_the_model_needs():
    raw = {"id": "d1", "name": "Lampe", "zone": "z1", "class": "light", "driverId": "x",
           "capabilitiesObj": {"onoff": {"value": True, "title": "On"}}, "settings": {"a": 1}}
    assert slim(raw, {"z1": "Salon"}) == {"id": "d1", "name": "Lampe", "zone": "Salon", "class": "light",
                                          "capabilities": {"onoff": True}}


def test_two_actions_in_tool_format():
    assert [a["function"]["name"] for a in ACTIONS] == ["get_device", "set_capability"]
    assert all(a["type"] == "function" and a["function"]["parameters"]["type"] == "object" for a in ACTIONS)


class Switch:  # stands in for the real Homey client
    def __init__(self, fail_first=False):
        self.sets, self.fail = [], fail_first

    def set(self, device_id, capability, value):
        self.sets.append((device_id, capability, value))
        if self.fail and len(self.sets) == 1:
            raise OSError("no answer")


ON = [{"id": "d1", "name": "Lampe Salon", "class": "light", "capabilities": {"onoff": True}},
      {"id": "d9", "name": "Porte", "class": "lock", "capabilities": {"onoff": False}}]


def test_toggle_flips_the_device_and_puts_it_back_as_it_was():
    homey = Switch()
    toggle(homey, ON, "lampe salon", pause_s=0)
    assert homey.sets == [("d1", "onoff", False), ("d1", "onoff", True)]


def test_toggle_restores_the_device_when_the_first_command_fails():
    homey = Switch(fail_first=True)
    with pytest.raises(OSError):
        toggle(homey, ON, "Lampe Salon", pause_s=0)
    assert homey.sets[-1] == ("d1", "onoff", True)


def test_toggle_refuses_a_lock_and_an_unknown_name():
    homey = Switch()
    for name in ("Porte", "Nothing"):
        with pytest.raises(ValueError):
            toggle(homey, ON, name, pause_s=0)
    assert homey.sets == []


def test_slim_removes_stray_spaces_around_a_device_name():  # seen on the real Homey: a name saved with a space at the end
    assert slim({"id": "d1", "name": " Lampe Salon ", "zone": "z"})["name"] == "Lampe Salon"


def test_a_value_sent_as_text_is_read_as_the_value_it_spells():  # mlx-lm sends "true" where Ollama sends true
    h = FakeHomey(DEVICES)
    for capability, sent, stored in [("onoff", "true", True), ("onoff", "False", False), ("dim", "0.4", 0.4)]:
        assert json.loads(h.call("set_capability", json.dumps({"device_id": "d1", "capability": capability, "value": sent}))) == {"ok": True}
        assert h.sets[-1] == ("d1", capability, stored)
    assert "error" in json.loads(h.call("set_capability", '{"device_id": "d1", "capability": "onoff", "value": "1"}'))


def test_snapshot_ids_are_short():  # a Homey id costs 33 tokens, once per device in every list
    assert [d["id"] for d in short_ids([{"id": "75908bfd-7506", "name": "a"}, {"id": "b778dc94-53b0", "name": "b"}])] == ["d1", "d2"]
