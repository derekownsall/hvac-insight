"""Where recordings are kept when HVAC_DATA is not set."""
from pathlib import Path

from hvac import config


def package(root: Path) -> Path:
    return root / "hvac" / "config.py"


def test_a_project_checkout_keeps_data_beside_the_code(tmp_path):
    assert config.default_data_dir(package(tmp_path / "project")) == tmp_path / "project" / "data"
    assert Path(config.DEFAULT_DATA_DIR) == Path(config.__file__).resolve().parent.parent / "data"


def test_an_installed_package_uses_a_per_user_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_user_data_dir", lambda: tmp_path / "user")
    for site in ("site-packages", "dist-packages"):
        assert config.default_data_dir(package(tmp_path / "lib" / site)) == tmp_path / "user"


def test_data_already_inside_an_installed_package_stays_where_it_is(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_user_data_dir", lambda: tmp_path / "user")
    site = tmp_path / "lib" / "site-packages"
    (site / "data").mkdir(parents=True)
    (site / "data" / "hvac.sqlite3").write_bytes(b"")
    assert config.default_data_dir(package(site)) == site / "data"


def test_per_user_folder_without_platformdirs(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "platformdirs", None)   # importing it fails
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert config._user_data_dir() == tmp_path / "hvac-insight"
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert config._user_data_dir() == tmp_path / "xdg" / "hvac-insight"
    monkeypatch.delenv("XDG_DATA_HOME")
    assert config._user_data_dir() == Path.home() / ".local" / "share" / "hvac-insight"
    monkeypatch.setattr(sys, "platform", "darwin")
    assert config._user_data_dir() == Path.home() / "Library" / "Application Support" / "hvac-insight"


def test_hvac_data_still_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("HVAC_DATA", str(tmp_path / "chosen"))
    assert config.data_dir() == tmp_path / "chosen"
