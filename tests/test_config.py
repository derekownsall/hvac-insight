from hvac import config


def test_settings_defaults_and_set(conn):
    assert config.get_setting(conn, "tz") == "America/New_York"
    config.set_setting(conn, "lat", "38.45")
    assert config.get_float(conn, "lat") == 38.45
    assert config.get_float(conn, "rated_btuh_47") is None
    config.set_setting(conn, "lat", "38.10")
    assert config.get_setting(conn, "lat") == "38.10"


def test_get_float_ignores_garbage(conn):
    config.set_setting(conn, "lon", "abc")
    assert config.get_float(conn, "lon") is None


def test_data_dir_env(monkeypatch, tmp_path):
    target = tmp_path / "d"
    monkeypatch.setenv("HVAC_DATA", str(target))
    assert config.data_dir() == target
    assert target.is_dir()


def test_defaults_keys():
    assert set(config.DEFAULTS) == {
        "tz", "lat", "lon", "location_name", "house_front_bearing", "rated_btuh_47",
        "rated_btuh_17", "rated_btuh_5", "ntfy_server", "ntfy_topic", "digest_hour", "dashboard_url",
        "web_host", "web_port", "web_allowed_hosts", "alerts_muted", "device_mac",
        "rated_cooling_btuh", "seer2", "eer2", "hspf2", "cop_5f", "ahri_ref", "outdoor_model", "indoor_model",
        "heat_pump_name", "refrigerant", "specs_source", "compressor_staging",
        "thermostat_source", "power_source", "ha_url", "ha_climate_entity", "ha_power_heat_pump",
        "ha_power_air_handler", "ha_power_whole_home", "shelly_host", "shelly_heat_pump_channel",
        "shelly_air_handler_channel", "electricity_price", "nws_station", "nws_station_name", "elevation_m", "floor_area_sqft",
        "housing_type", "heartbeat_url", "sensor_token",
        "indoor_freeze_f", "indoor_overheat_f", "filter_interval_run_hours", "filter_interval_days",
        "control_enabled", "autopilot_mode", "autopilot_home_heat", "autopilot_sleep_heat",
        "autopilot_home_cool", "autopilot_sleep_cool", "autopilot_sleep_start", "autopilot_sleep_end",
        "autopilot_override_hours", "autopilot_override_until", "autopilot_max_boost_f",
        "duct_efficiency",
    }
    assert config.DEFAULTS["web_port"] == "8765"
