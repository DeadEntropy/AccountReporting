"""Settings: `config/bkconfig.ini` (no secrets, no paths) plus folder paths from environment variables."""

from __future__ import annotations

import configparser
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from bkfeed.schedule import DEFAULTS as SCHEDULE_DEFAULTS, Schedule

ENVIRONMENTS = ("sandbox", "production")
DEFAULT_CONFIG = Path("config") / "bkconfig.ini"  # relative to the working directory, like bkanalysis' config.ini
LABEL_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")  # labels become folder names


class ConfigError(RuntimeError):
    pass


def validate_env_label(env: str, label: str) -> None:
    """Refuse an unknown environment or a label that can't be a folder name (ValueError)."""
    if env not in ENVIRONMENTS:
        raise ValueError(f"environment must be one of {ENVIRONMENTS}, got {env!r}")
    if not LABEL_PATTERN.fullmatch(label):  # match() would accept a trailing newline
        raise ValueError(f"Invalid connection label {label!r}: lowercase letters, digits and '-' only")


@dataclass(frozen=True)
class Connection:
    label: str
    institution_id: str | None
    enabled: bool


@dataclass(frozen=True)
class Settings:
    environment: str
    connections: dict[str, Connection]
    plaid_path: Path
    secrets_path: Path
    data_path: Path
    schedule: Schedule = field(default_factory=Schedule.parse)  # [schedule]; the defaults: 05:00 daily, New York
    build: bool = False  # [bkfeed] build: refresh also rebuilds data_manager.csv (see build.py)
    ref_currency: str = "USD"  # [bkfeed] ref_currency: the currency the build's data_market.csv prices are in

    def enabled_labels(self) -> list[str]:
        return [label for label, conn in self.connections.items() if conn.enabled]


def load(config_file: str | Path | None = None, environment: str | None = None) -> Settings:
    """Read the settings. `environment` overrides `[bkfeed] environment` (default: sandbox)."""
    path = Path(config_file) if config_file else DEFAULT_CONFIG
    # No interpolation: values are plain text, so a '%' can never raise while reading them.
    parser = configparser.ConfigParser(inline_comment_prefixes=(";", "#"), interpolation=None)
    try:
        if not parser.read(path):
            raise ConfigError(f"No config file at {path.resolve()}")
    except configparser.Error as exc:  # duplicate sections/options, missing section header, bad syntax
        raise ConfigError(f"Invalid config file {path}: {exc}") from exc

    env = environment or parser.get("bkfeed", "environment", fallback="sandbox")

    if env not in ENVIRONMENTS:
        raise ConfigError(f"environment must be one of {ENVIRONMENTS}, got {env!r}")

    connections = {}
    for section in parser.sections():
        if not section.startswith("connection:"):
            continue
        label = section.split(":", 1)[1].strip()
        try:
            validate_env_label(env, label)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        if label in connections:
            raise ConfigError(f"Connection {label!r} is defined twice in {path}")
        try:
            enabled = parser.getboolean(section, "enabled", fallback=True)
        except ValueError as exc:
            raise ConfigError(f"[{section}] enabled must be true or false: {exc}") from exc
        connections[label] = Connection(
            label=label,
            institution_id=parser.get(section, "institution_id", fallback=None),
            enabled=enabled,
        )

    schedule = _load_schedule(parser, path)
    try:
        build = parser.getboolean("bkfeed", "build", fallback=False)
    except ValueError as exc:
        raise ConfigError(f"[bkfeed] build must be true or false: {exc}") from exc
    ref_currency = parser.get("bkfeed", "ref_currency", fallback="USD").strip().upper()
    if not re.fullmatch(r"[A-Z]{3}", ref_currency):
        raise ConfigError(f"[bkfeed] ref_currency must be a 3-letter currency code, not {ref_currency!r}")

    return Settings(
        environment=env,
        connections=connections,
        plaid_path=Path(os.environ.get("PLAID_PATH", "/plaid")),
        secrets_path=Path(os.environ.get("SECRETS_PATH", "/secrets")),
        data_path=Path(os.environ.get("DATA_PATH", "/data")),
        schedule=schedule,
        build=build,
        ref_currency=ref_currency,
    )


def _load_schedule(parser: configparser.ConfigParser, path: Path) -> Schedule:
    """The [schedule] section (every setting optional, see schedule.py). Unknown names are refused, so a typo or the
    old `time =` (now `times =`) is reported instead of silently falling back to the default."""
    if not parser.has_section("schedule"):
        return Schedule.parse()
    unknown = sorted(set(parser["schedule"]) - set(SCHEDULE_DEFAULTS))
    if unknown:
        raise ConfigError(f"[schedule] in {path}: unknown setting(s) {', '.join(unknown)}; "
                          f"known: {', '.join(SCHEDULE_DEFAULTS)}")
    try:
        return Schedule.parse(**{name: parser.get("schedule", name, fallback=default)
                                 for name, default in SCHEDULE_DEFAULTS.items()})
    except ValueError as exc:
        raise ConfigError(f"[schedule] in {path}: {exc}") from exc
