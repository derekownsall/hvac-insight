import copy
import json
from pathlib import Path

from hvac.cloud.parse import (
    MODE_NAMES,
    Sample,
    config_snapshot,
    mode_name,
    parse_live,
    parse_record,
    same_state,
)

FIX = Path(__file__).parent / "fixtures"
MAC = "AABBCCDDEE00"


def _live():
    return json.loads((FIX / "live_state_update.json").read_text(encoding="utf-8"))


def _record():
    return json.loads((FIX / "device_record.json").read_text(encoding="utf-8"))


def test_parse_live_fixture():
    msg = _live()
    assert "mid" in msg and "MID" in msg
    s = parse_live(msg, MAC, 1797193540)
    assert s == Sample(
        ts=1797193540,
        indoor_temp=69.0,
        indoor_rh=50.0,
        mode=1,
        heat_sp=71.0,
        cool_sp=64.0,
        equipment_status=1,
        stage=1,
        fan_running=True,
        aux_power=False,
        preset_id=0,
        hold_active=False,
        action_source="iOS",
        status_changed_ts=1797193533,
    )
    assert mode_name(s.mode) == "heat"


def test_parse_record_fixture():
    dev = _record()
    s = parse_record(dev, 1797193600)
    assert s.ts == 1797193600
    assert s.indoor_temp == 69.0
    assert s.indoor_rh == 50.0
    assert s.heat_sp == float(dev["preferences"]["manualSettings"]["heatSetPoint"])
    assert s.cool_sp == float(dev["preferences"]["manualSettings"]["coolSetPoint"])
    assert isinstance(s.equipment_status, int) and s.equipment_status == 1
    assert s.mode == 1 and s.stage == 1
    assert s.fan_running is True and s.aux_power is False
    assert s.status_changed_ts == 1797193533
    assert s.action_source == "iOS"
    # live and record agree on the same moment
    assert same_state(s, parse_live(_live(), MAC, 5))


def test_parse_unknown_and_partial_messages():
    msg = _live()

    assert parse_live(msg, "AABBCCDDEEFF", 1) is None

    other = copy.deepcopy(msg)
    other["message_type"] = "DeviceSettingsAck"
    assert parse_live(other, MAC, 1) is None

    no_status = copy.deepcopy(msg)
    del no_status["action"]["equipment_status"]
    assert parse_live(no_status, MAC, 1) is None
    no_action = copy.deepcopy(msg)
    no_action["action"] = None
    assert parse_live(no_action, MAC, 1) is None

    no_env = copy.deepcopy(msg)
    del no_env["lat_env_var"]
    s = parse_live(no_env, MAC, 1)
    assert s is not None and s.indoor_temp is None and s.indoor_rh is None
    assert s.equipment_status == 1

    odd = copy.deepcopy(msg)
    odd["action"]["mode"] = 7
    odd["action"]["manual_settings"]["heat_set_point"] = "abc"
    odd["action"]["manual_settings"]["cool_set_point"] = ""
    odd["lat_env_var"]["humidity"] = ""
    s = parse_live(odd, MAC, 1)
    assert s.mode == 7 and mode_name(7) == "unknown"
    assert s.heat_sp is None and s.cool_sp is None and s.indoor_rh is None

    assert mode_name(None) == "unknown"
    assert MODE_NAMES[1] == "heat"

    # a record with nothing in it still yields a Sample
    empty = parse_record({}, 9)
    assert empty.ts == 9 and empty.indoor_temp is None and empty.equipment_status is None


def test_config_snapshot_stable():
    dev = _record()
    snap = config_snapshot(dev)
    assert set(snap) == {
        "equipmentSettings",
        "thresholdSettings",
        "tempCalibrationOffset",
        "humCalibrationOffset",
        "presets",
    }
    assert all(isinstance(v, str) for v in snap.values())
    assert json.loads(snap["tempCalibrationOffset"]) == dev["preferences"]["tempCalibrationOffset"]

    def reorder(o):
        if isinstance(o, dict):
            return {k: reorder(o[k]) for k in reversed(list(o))}
        if isinstance(o, list):
            return [reorder(x) for x in o]
        return o

    assert config_snapshot(reorder(dev)) == snap


def test_on_off_and_mac_normalisation_and_preset_order():
    msg = _live()
    for v, want in (("on", True), ("off", False), ("ON", True), ("maybe", None), ("", None), (1, None)):
        msg["action"]["fan_running"] = v
        assert parse_live(msg, MAC, 1).fan_running is want
    assert parse_live(_live(), "aa:bb:cc:dd:ee:00", 1) is not None
    other = _live()
    other["mac_address"] = "aa-bb-cc-dd-ee-00"
    assert parse_live(other, MAC, 1) is not None

    dev = _record()
    reordered = copy.deepcopy(dev)
    reordered["presets"].reverse()
    assert len(dev["presets"]) > 1
    assert config_snapshot(reordered) == config_snapshot(dev)
    changed = copy.deepcopy(dev)
    changed["presets"][0]["heatSetPoint"] = "99.0"
    assert config_snapshot(changed)["presets"] != config_snapshot(dev)["presets"]


def test_removed_mac_matches_and_auto_mode_infers_direction():
    from hvac.analysis.direction import effective_mode_name
    from hvac.cloud.parse import is_offline

    msg = _live()
    msg["mac_address"] = "removed"
    assert parse_live(msg, MAC, 100) is not None
    msg["device_status"] = 0
    assert is_offline("live", msg, MAC) is True

    # SmartHVAC AUTO mode (3) active heating vs active cooling
    auto_heat = _live()
    auto_heat["action"]["mode"] = 3
    auto_heat["action"]["equipment_status"] = 1
    auto_heat["action"]["manual_settings"]["auto_heat_set_point"] = "68.0"
    auto_heat["action"]["manual_settings"]["auto_cool_set_point"] = "75.0"
    auto_heat["lat_env_var"]["temperature"] = "67.0"
    sh = parse_live(auto_heat, MAC, 200)
    assert sh is not None and sh.mode == 3
    assert sh.heat_sp == 68.0 and sh.cool_sp == 75.0
    assert effective_mode_name(sh.mode, sh.action_source) == "heat"

    auto_cool = copy.deepcopy(auto_heat)
    auto_cool["lat_env_var"]["temperature"] = "76.0"
    sc = parse_live(auto_cool, MAC, 300)
    assert sc is not None and effective_mode_name(sc.mode, sc.action_source) == "cool"

    rec_auto = _record()
    rec_auto["preferences"]["mode"] = 3
    rec_auto["preferences"]["equipmentStatus"] = 1
    rec_auto["preferences"]["manualSettings"]["autoHeatSetPoint"] = "68.0"
    rec_auto["preferences"]["manualSettings"]["autoCoolSetPoint"] = "75.0"
    rec_auto["latEnv"]["temp"] = 68.0
    sr = parse_record(rec_auto, 400)
    assert effective_mode_name(sr.mode, sr.action_source) == "heat"


def test_cooling_equipment_status_2_normalizes_to_running_1():
    from hvac.analysis.direction import effective_mode_name

    # Real SmartHVAC MST04 cooling payload: mode=2, equipment_status=2, equipment_power="on"
    cool_live = _live()
    cool_live["action"]["mode"] = 2
    cool_live["action"]["equipment_status"] = 2
    cool_live["action"]["equipment_power"] = "on"
    cool_live["action"]["equipment_stage"] = 1
    sc = parse_live(cool_live, MAC, 500)
    assert sc is not None
    assert sc.mode == 2 and sc.equipment_status == 1 and sc.stage == 1
    assert effective_mode_name(sc.mode, sc.action_source) == "cool"

    # REST record cooling payload: mode=2, equipmentStatus=2, equipmentPower="on"
    cool_rec = _record()
    cool_rec["preferences"]["mode"] = 2
    cool_rec["preferences"]["equipmentStatus"] = 2
    cool_rec["preferences"]["equipmentPower"] = "on"
    rc = parse_record(cool_rec, 600)
    assert rc.mode == 2 and rc.equipment_status == 1

    # AUTO mode (3) with hardware equipment_status=2 directly marks cooling
    auto_cool_hw = _live()
    auto_cool_hw["action"]["mode"] = 3
    auto_cool_hw["action"]["equipment_status"] = 2
    auto_cool_hw["lat_env_var"]["temperature"] = "70.0"
    ac = parse_live(auto_cool_hw, MAC, 700)
    assert ac is not None and ac.equipment_status == 1
    assert effective_mode_name(ac.mode, ac.action_source) == "cool"
