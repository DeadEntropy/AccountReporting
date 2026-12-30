"""Settings: `config/bkamazon.ini` (no secrets, no paths) plus two folders from environment variables.

    [bkamazon]
    accounts     = alice, bob      ; one folder and one session each; names are yours, not Amazon's
    history_from = 2026-01-01      ; how far back the first pull goes
    window_days  = 30              ; every later pull reads this many days again (late charges, refunds)

    [schedule]                     ; as in bkconfig.ini (bkfeed/schedule.py); before the build
    times        = 04:30

BKAMAZON_PATH: where the files go (default /amazon). BKAMAZON_SESSIONS: the sign-in sessions (default /sessions): a
session is a login to the account, so that folder stays on the server's own disk, owner-only. (Not AMAZON_...: the
amazon-orders library reads every variable with that prefix as one of its own settings.)
"""

from __future__ import annotations

import configparser
import datetime as dt
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from bkfeed.schedule import DEFAULTS as SCHEDULE_DEFAULTS, Schedule

DEFAULT_CONFIG = Path("config") / "bkamazon.ini"
ACCOUNT_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")  # a folder name
KNOWN = {"accounts", "history_from", "window_days"}


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    accounts: tuple[str, ...]
    history_from: dt.date
    data_path: Path
    sessions_path: Path
    window_days: int = 30
    schedule: Schedule = field(default_factory=lambda: Schedule.parse(times="04:30"))


def load(config_file: str | Path | None = None) -> Settings:
    path = Path(config_file) if config_file else DEFAULT_CONFIG
    parser = configparser.ConfigParser(inline_comment_prefixes=(";", "#"), interpolation=None)
    try:
        if not parser.read(path):
            raise ConfigError(f"No config file at {path.resolve()}")
    except configparser.Error as exc:
        raise ConfigError(f"Invalid config file {path}: {exc}") from exc
    if not parser.has_section("bkamazon"):
        raise ConfigError(f"{path} has no [bkamazon] section")
    section = parser["bkamazon"]
    _refuse_unknown(section, KNOWN, path)

    accounts = _accounts(section.get("accounts", ""))
    try:
        history_from = dt.date.fromisoformat(section.get("history_from", ""))
    except ValueError:
        raise ConfigError("[bkamazon] history_from: a date like 2026-01-01 is needed") from None
    try:
        window_days = int(section.get("window_days", "30"))
    except ValueError:
        window_days = 0
    if window_days < 1:
        raise ConfigError("[bkamazon] window_days: a whole number of days, 1 or more")

    return Settings(
        accounts=accounts,
        history_from=history_from,
        window_days=window_days,
        data_path=Path(os.environ.get("BKAMAZON_PATH", "/amazon")),
        sessions_path=Path(os.environ.get("BKAMAZON_SESSIONS", "/sessions")),
        schedule=_load_schedule(parser, path),
    )


def _accounts(text: str) -> tuple[str, ...]:
    accounts = tuple(name.strip() for name in text.split(",") if name.strip())
    if not accounts:
        raise ConfigError("[bkamazon] accounts: at least one name is needed")
    for name in accounts:
        if not ACCOUNT_PATTERN.fullmatch(name):
            raise ConfigError(f"[bkamazon] accounts: {name!r}: lowercase letters, digits and '-' only")
    if len(set(accounts)) != len(accounts):
        raise ConfigError("[bkamazon] accounts: a name is there twice")
    return accounts


def _refuse_unknown(section, known, path: Path) -> None:
    unknown = sorted(set(section) - set(known))
    if unknown:
        raise ConfigError(f"[{section.name}] in {path}: unknown setting(s) {', '.join(unknown)}; "
                          f"known: {', '.join(sorted(known))}")


def _load_schedule(parser: configparser.ConfigParser, path: Path) -> Schedule:
    values = {**SCHEDULE_DEFAULTS, "times": "04:30"}
    if parser.has_section("schedule"):
        _refuse_unknown(parser["schedule"], SCHEDULE_DEFAULTS, path)
        values.update(parser["schedule"])
    try:
        return Schedule.parse(**values)
    except ValueError as exc:
        raise ConfigError(f"[schedule] in {path}: {exc}") from exc
