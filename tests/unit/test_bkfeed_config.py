"""bkfeed.config: settings file + path environment variables."""

import re
from pathlib import Path

import pytest

from bkfeed import config
from bkfeed.schedule import Schedule

# A bkconfig.ini using every setting: environment, schedule, three connections.
SAMPLE_CONFIG = """
[bkfeed]
environment = production            ; inline comment

[schedule]
times       = 17:00, 06:30
days        = Mon, thu
timezone    = Europe/London
retry_after = 5

[connection:bank-a]
institution_id = ins_1
enabled        = true

[connection:bank-b]
institution_id = ins_2
enabled        = false

[connection:bank-c]
"""


@pytest.fixture
def config_file(tmp_path):
    """Path to a bkconfig.ini holding SAMPLE_CONFIG."""
    path = tmp_path / "bkconfig.ini"
    path.write_text(SAMPLE_CONFIG)
    return path


def test_load_reads_settings_and_connections(config_file, monkeypatch):
    monkeypatch.delenv("PLAID_PATH", raising=False)
    monkeypatch.delenv("SECRETS_PATH", raising=False)
    monkeypatch.delenv("DATA_PATH", raising=False)
    s = config.load(config_file)
    assert s.environment == "production"
    assert s.schedule == Schedule.parse("06:30, 17:00", "mon, thu", "Europe/London", "5")
    assert set(s.connections) == {"bank-a", "bank-b", "bank-c"}
    assert s.connections["bank-a"].institution_id == "ins_1"
    assert s.connections["bank-c"].institution_id is None
    assert s.enabled_labels() == ["bank-a", "bank-c"]  # enabled defaults to true
    assert (s.plaid_path, s.secrets_path, s.data_path) == (Path("/plaid"), Path("/secrets"), Path("/data"))


def test_paths_come_from_environment(config_file, monkeypatch, tmp_path):
    monkeypatch.setenv("PLAID_PATH", str(tmp_path / "p"))
    monkeypatch.setenv("SECRETS_PATH", str(tmp_path / "s"))
    monkeypatch.setenv("DATA_PATH", str(tmp_path / "d"))
    s = config.load(config_file)
    assert (s.plaid_path, s.secrets_path, s.data_path) == (tmp_path / "p", tmp_path / "s", tmp_path / "d")


def test_environment_override_and_default(config_file, tmp_path):
    assert config.load(config_file, "sandbox").environment == "sandbox"
    minimal = tmp_path / "minimal.ini"
    minimal.write_text("[connection:x]\n")
    s = config.load(minimal)
    assert s.environment == "sandbox"  # safe default
    assert s.schedule == Schedule.parse() == Schedule.parse("05:00", "daily", "America/New_York", "15")


def test_missing_file(tmp_path):
    with pytest.raises(config.ConfigError, match="No config file"):
        config.load(tmp_path / "absent.ini")


def test_invalid_environment(config_file):
    with pytest.raises(config.ConfigError, match="environment must be"):
        config.load(config_file, "development")


@pytest.mark.parametrize("label", ["Bank", "bank_a", "../escape", "-lead", "a" * 65])
def test_invalid_labels_are_refused(tmp_path, label):
    path = tmp_path / "bad.ini"
    path.write_text(f"[connection:{label}]\n")
    with pytest.raises(config.ConfigError, match="Invalid connection label"):
        config.load(path)


@pytest.mark.parametrize("text, match", [
    ("[connection:x]\nenabled = maybe\n", "enabled must be true or false"),
    ("[connection:x]\nenabled = true\nenabled = false\n", "Invalid config file"),  # duplicate option
    ("[connection:x]\n[connection:x]\n", "Invalid config file"),  # duplicate section
    ("environment = sandbox\n", "Invalid config file"),  # no section header
])
def test_malformed_config_is_a_config_error(tmp_path, text, match):
    path = tmp_path / "bad.ini"
    path.write_text(text)
    with pytest.raises(config.ConfigError, match=match):
        config.load(path)


def test_duplicate_label_after_normalisation_is_refused(tmp_path):
    config_file = tmp_path / "bk.ini"
    config_file.write_text("[connection:chase]\ninstitution_id = ins_56\n[connection: chase ]\nenabled = false\n")
    with pytest.raises(config.ConfigError, match="defined twice"):
        config.load(config_file)


def test_percent_sign_is_plain_text(tmp_path):
    config_file = tmp_path / "bk.ini"
    config_file.write_text("[connection:chase]\ninstitution_id = ins_%56\nenabled = true\n")
    assert config.load(config_file).connections["chase"].institution_id == "ins_%56"


def test_label_with_a_trailing_newline_is_refused():
    with pytest.raises(ValueError, match="Invalid connection label"):
        config.validate_env_label("sandbox", "bank\n")


@pytest.mark.parametrize("line, message", [
    ("time = 05:00", "unknown setting(s) time; known: times, days, timezone, retry_after"),  # the old name
    ("times = 5am", "times: '5am' is not a time of day"),
    ("days = weekdays", "days: 'weekdays' is not 'daily' or a weekday"),
    ("timezone = Mars/Olympus", "timezone: 'Mars/Olympus' is not a known time zone"),
    ("retry_after = 0", "retry_after: '0' is not a whole number of minutes"),
])
def test_invalid_schedule_is_a_config_error(tmp_path, line, message):
    path = tmp_path / "bkconfig.ini"
    path.write_text(f"[schedule]\n{line}\n[connection:x]\n")
    with pytest.raises(config.ConfigError, match=re.escape(message)):
        config.load(path)
