"""Secrets folder: Plaid credentials (`.env`), access tokens (`items.json`) and their backups.

The only module that touches secrets: everything else gets a Plaid client or a token through it, so the safety rules
below are enforced in one place.

Two sides:
- Read side (`make_client`, `access_token`, `has_item`, `list_items`, `token_locations`...): used by `fetch` every
  day and by `reauth`, which is why the scheduled container can mount the folder read-only.
- Write side (`save_item_safely`, backups, recovery files, the pending Link session, `restore_from_backup`): used only
  by `bkfeed.link`, i.e. when a person links a bank from a notebook.

Layout of the secrets folder (local disk, directory 700, files 600):

    .env                  PLAID_CLIENT_ID, PLAID_SECRET_SANDBOX, PLAID_SECRET_PRODUCTION
    items.json            {env: {label: {"access_token": ..., "item_id": ..., "institution": ..., "created_at": ...}}}
    token-backups/        write-once, read-only (400) copy of each token: <env>-<label>-<item_id>.json
    pending_link.json     the Link session of a link in progress (written before sign-in, removed once saved)
    RECOVERY-<env>-<label>-<time>.json   emergency copy of a token that could not be saved in items.json

Rules:
- Every secrets file is checked before use: owned by the current user, no group/other access, not a symlink, not on
  a network filesystem.
- Secrets are read into memory only (never exported to os.environ), and nothing here returns a secret for display.
- The environment is always passed explicitly: the Plaid SDK defaults to PRODUCTION.
- A stored token is never removed or changed: writes to items.json may only add connections. A Plaid Trial slot is
  never freed, so a lost token is a lost slot.
- `fetch`, `reauth` and `link` read this folder; only `bkfeed.link` (a library, called from a notebook) writes to it.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import os
import re
import secrets
import stat
from pathlib import Path

from dotenv import dotenv_values
from plaid import Plaid

from bkfeed.config import ENVIRONMENTS
from bkfeed.file_utils import fsync_dir, publish_new_file, utc_stamp
from bkfeed.plaid_utils import API_VERSION, PLAID_ENVIRONMENTS

SECRET_KEYS = {env: f"PLAID_SECRET_{env.upper()}" for env in ENVIRONMENTS}  # PLAID_SECRET_SANDBOX, ..._PRODUCTION
NETWORK_FS = {"nfs", "nfs4", "cifs", "smb3", "smbfs", "fuse.sshfs", "9p"}
ITEMS_FILE = "items.json"
BACKUP_DIR = "token-backups"
PENDING_FILE = "pending_link.json"
LOCK_FILE = ".items.lock"
RECOVERY_PREFIX = "RECOVERY-"

ENV_TEMPLATE = (
    "# Plaid credentials: https://dashboard.plaid.com/developers/keys\n"
    "# Local disk only. Never copy this file onto a network share, into a repo or a chat.\n"
    "PLAID_CLIENT_ID=\n"
    "PLAID_SECRET_SANDBOX=\n"
    "PLAID_SECRET_PRODUCTION=\n"
)


class InsecureSecretsError(RuntimeError):
    """A secrets file or folder is not safe to use (permissions, owner, symlink or network filesystem)."""


class MissingSecretError(RuntimeError):
    """A credential needed for the requested environment is absent from `.env`."""


class BackupMismatchError(RuntimeError):
    """A connection's backup exists but can't be read or holds another token or item. Backups are write-once, so it
    is reported, never replaced."""


class TokenNotSavedError(RuntimeError):
    """Neither items.json nor the emergency recovery file could be written. `access_token` and `item_id` hold the
    token so the caller can still save it; never display them."""

    def __init__(self, message: str, *, access_token: str, item_id: str):
        super().__init__(message)
        self.access_token = access_token
        self.item_id = item_id


def masked(value: str | None) -> str:
    """Show only whether a secret is present and its length, never its characters."""
    return "<missing>" if not value else f"<set, {len(value)} chars>"


def _fs_type(path: Path) -> str:
    """Filesystem type of the mount holding `path` (longest matching mount point in /proc/mounts)."""
    path = path.resolve()
    best, fstype = "", "unknown"
    with open("/proc/mounts", encoding="utf-8") as mounts:
        for line in mounts:
            _, mnt, typ, *_ = line.split()
            mnt = mnt.replace("\\040", " ")
            if (str(path) == mnt or str(path).startswith(mnt.rstrip("/") + "/")) and len(mnt) > len(best):
                best, fstype = mnt, typ
    return fstype


def check_secure(path: Path, *, is_dir: bool = False) -> None:
    """Refuse a secrets file or folder that is missing, a symlink, not ours, group/other-accessible or on a network mount."""
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_symlink():
        raise InsecureSecretsError(f"{path} is a symlink; refusing.")
    st = path.stat()
    if st.st_uid != os.getuid():
        raise InsecureSecretsError(f"{path} is not owned by the current user (uid {os.getuid()}).")
    if stat.S_IMODE(st.st_mode) & 0o077:
        want = "700" if is_dir else "600"
        raise InsecureSecretsError(f"{path} has mode {oct(stat.S_IMODE(st.st_mode))}; run: chmod {want} '{path}'")
    fs = _fs_type(path)
    if fs in NETWORK_FS:
        raise InsecureSecretsError(f"{path} is on a network filesystem ({fs}); secrets must stay on local disk.")


def init_secrets_dir(secrets_path: Path) -> None:
    """Create the secrets folder (700) and an empty `.env` template (600) if missing. Never overwrites, and never
    changes an existing folder: one that is not safe (loose permissions, not ours, symlink, network) is refused."""
    if secrets_path.exists() or secrets_path.is_symlink():
        check_secure(secrets_path, is_dir=True)
    else:
        secrets_path.mkdir(mode=0o700, parents=True)
        os.chmod(secrets_path, 0o700)  # mkdir's mode is reduced by the umask
        check_secure(secrets_path, is_dir=True)
    try:
        fd = os.open(secrets_path / ".env", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(ENV_TEMPLATE)


def credentials_status(secrets_path: Path) -> dict[str, str]:
    """Which credentials are present in `.env`, masked: safe to display."""
    creds = _credentials(secrets_path)
    return {key: masked(creds.get(key)) for key in ("PLAID_CLIENT_ID", *SECRET_KEYS.values())}


def _credentials(secrets_path: Path) -> dict[str, str]:
    """Non-empty values of `.env`, after checking the folder and the file. Kept in memory, never in os.environ."""
    check_secure(secrets_path, is_dir=True)
    env_file = secrets_path / ".env"
    check_secure(env_file)
    return {k: v for k, v in dotenv_values(env_file).items() if v}


def make_client(secrets_path: Path, env: str) -> Plaid:
    """Plaid client for `env`. The secret only lives inside the client object."""
    if env not in PLAID_ENVIRONMENTS:
        raise ValueError(f"env must be one of {list(PLAID_ENVIRONMENTS)}, got {env!r}")
    creds = _credentials(secrets_path)
    client_id, secret = creds.get("PLAID_CLIENT_ID"), creds.get(SECRET_KEYS[env])
    if env == "production" and client_id and not secret:
        raise MissingSecretError(
            f"{SECRET_KEYS[env]} is empty in {secrets_path / '.env'}. It is left out on purpose so that nothing calls "
            "production by accident; the owner pastes it back from the Plaid dashboard when production is needed."
        )
    if not client_id or not secret:
        raise MissingSecretError(
            f"Missing PLAID_CLIENT_ID or {SECRET_KEYS[env]} in {secrets_path / '.env'} "
            f"(client_id {masked(client_id)}, secret {masked(secret)})."
        )
    # No automatic retries; 120 s timeout because the first sync after the history backfill can be slow.
    return Plaid(
        environment=PLAID_ENVIRONMENTS[env],
        client_id=client_id,
        secret=secret,
        version=API_VERSION,
        timeout=120,
        max_retries=0,
    )


# --- Reading (fetch and link) -------------------------------------------------------------------------------------


def _read_items(secrets_path: Path) -> dict:
    """items.json as a dict ({} if it doesn't exist yet), after checking the folder and the file."""
    check_secure(secrets_path, is_dir=True)
    items_file = secrets_path / ITEMS_FILE
    if not items_file.exists():
        return {}
    check_secure(items_file)
    return json.loads(items_file.read_text(encoding="utf-8"))


def has_item(secrets_path: Path, env: str, label: str) -> bool:
    """Whether items.json holds a token for env/label."""
    return label in _read_items(secrets_path).get(env, {})


def access_token(secrets_path: Path, env: str, label: str) -> str:
    """Token for an API call. Pass it straight to the client; never display or log it."""
    if not has_item(secrets_path, env, label):
        raise KeyError(f"No access token for {env}/{label} in {secrets_path / ITEMS_FILE} (link it first).")
    return access_token_from(secrets_path / ITEMS_FILE, env, label)


def item_summary(secrets_path: Path, env: str, label: str) -> dict:
    """Stored metadata for a connection, without the token."""
    entry = _read_items(secrets_path).get(env, {}).get(label, {})
    return {k: v for k, v in entry.items() if k != "access_token"}


def list_items(secrets_path: Path) -> list[dict]:
    """Every stored connection, without tokens: env, label, item ID, institution, creation time, backup present."""
    return [
        {
            "env": env,
            "label": label,
            "item_id": entry["item_id"],
            "institution": entry.get("institution"),
            "created_at": entry.get("created_at"),
            "backup": _backup_path(secrets_path, env, label, entry["item_id"]).exists(),
        }
        for env, items in _read_items(secrets_path).items()
        for label, entry in items.items()
    ]


def _files_for_connection(folder: Path, prefix: str, env: str, label: str, own_name: re.Pattern) -> list[Path]:
    """Files in `folder` named `<prefix>...json` whose content says env/label. A name prefix alone is not enough:
    label "bank" would also match the files of "bank-a".

    A file that can't be read (cut short by a crash) can't say whose it is: it counts only for the label its exact
    name belongs to (`own_name`), so it never blocks another connection, and still blocks a new link of its own."""
    if folder.is_symlink():
        raise InsecureSecretsError(f"{folder} is a symlink; refusing.")
    if not folder.is_dir():
        return []
    check_secure(folder, is_dir=True)
    found = []
    for p in sorted(folder.glob(f"{prefix}*.json")):
        check_secure(p)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            if own_name.fullmatch(p.name):
                found.append(p)
            continue
        if isinstance(data, dict) and (data.get("env"), data.get("label")) == (env, label):
            found.append(p)
    return found


def _backups(secrets_path: Path, env: str, label: str) -> list[Path]:
    # <env>-<label>-<item_id>.json; Plaid item IDs contain no '-'
    own = re.compile(rf"{re.escape(env)}-{re.escape(label)}-[^-]+\.json")
    return _files_for_connection(secrets_path / BACKUP_DIR, f"{env}-{label}-", env, label, own)


def _recoveries(secrets_path: Path, env: str, label: str) -> list[Path]:
    # RECOVERY-<env>-<label>-<UTC time>-<8 hex>.json
    own = re.compile(rf"{re.escape(RECOVERY_PREFIX)}{re.escape(env)}-{re.escape(label)}-\d{{8}}T\d{{6}}Z-[0-9a-f]{{8}}\.json")
    return _files_for_connection(secrets_path, f"{RECOVERY_PREFIX}{env}-{label}-", env, label, own)


def has_backup(secrets_path: Path, env: str, label: str) -> bool:
    return bool(_backups(secrets_path, env, label))


def has_recovery(secrets_path: Path, env: str, label: str) -> bool:
    return bool(_recoveries(secrets_path, env, label))


def token_locations(secrets_path: Path, env: str, label: str) -> list[str]:
    """Where a token for env/label is already kept: items.json, a backup, a recovery file. Empty = never linked."""
    found = []
    if has_item(secrets_path, env, label):
        found.append(ITEMS_FILE)
    found += [f"{BACKUP_DIR}/{p.name}" for p in _backups(secrets_path, env, label)]
    found += [p.name for p in _recoveries(secrets_path, env, label)]
    return found


# --- Writing (used by bkfeed.link only) ---------------------------------------------------------------------------


def _write_private(path: Path, data: dict) -> None:
    """Atomic write, mode 600 from creation (never a moment where the file is readable by others)."""
    check_secure(path.parent, is_dir=True)
    tmp = path.with_name(f".{path.name}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


@contextlib.contextmanager
def _items_lock(secrets_path: Path):
    """Exclusive lock around every read-modify-write of items.json, so concurrent saves can't lose an addition."""
    check_secure(secrets_path, is_dir=True)
    fd = os.open(secrets_path / LOCK_FILE, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _tokens(data: dict) -> dict[tuple[str, str], str]:
    """{(env, label): token} of an items.json dict: what the write guard compares before and after."""
    return {(env, label): v["access_token"] for env, items in data.items() for label, v in items.items()}


def _write_items(secrets_path: Path, data: dict) -> None:
    """Guard: a write may ADD connections, never remove one or change its token."""
    before, after = _tokens(_read_items(secrets_path)), _tokens(data)
    lost = sorted(k for k, token in before.items() if after.get(k) != token)
    if lost:
        raise RuntimeError(f"Refusing to write {ITEMS_FILE}: it would remove or change the token of {lost}.")
    _write_private(secrets_path / ITEMS_FILE, data)


def _backup_path(secrets_path: Path, env: str, label: str, item_id: str) -> Path:
    """Where the write-once backup of a connection's token lives: token-backups/<env>-<label>-<item_id>.json."""
    return secrets_path / BACKUP_DIR / f"{env}-{label}-{item_id}.json"


def _write_backup(secrets_path: Path, env: str, label: str, entry: dict) -> Path:
    """Write-once copy of a new token: its own read-only file (400), never opened for writing again, so later bugs
    in items.json cannot reach it. Written complete under a hidden temporary name, then published with a hard link,
    which (unlike a rename) refuses to replace an existing backup: a crash never leaves a half-written backup."""
    _checked_backup_dir(secrets_path, create=True)
    path = _backup_path(secrets_path, env, label, entry["item_id"])
    publish_new_file(path, json.dumps({"env": env, "label": label, **entry}, indent=2), 0o400)
    return path


def _checked_backup_dir(secrets_path: Path, *, create: bool = False) -> Path:
    """The backups folder, refused if it is a symlink or not owner-only (it could point somewhere others can write)."""
    folder = secrets_path / BACKUP_DIR
    if folder.is_symlink():
        raise InsecureSecretsError(f"{folder} is a symlink; refusing.")
    if create:
        folder.mkdir(mode=0o700, exist_ok=True)
    check_secure(folder, is_dir=True)
    return folder


def ensure_backup(secrets_path: Path, env: str, label: str) -> bool:
    """Make sure a connection in items.json has a valid write-once backup: write it if missing (a save that stopped
    between the two writes) and return True; return False if a matching one is there. A backup that can't be read
    or holds another token or item is never replaced (write-once): BackupMismatchError, to be looked at by hand.
    No Plaid call."""
    with _items_lock(secrets_path):
        entry = _read_items(secrets_path).get(env, {}).get(label)
        if entry is None:
            raise KeyError(f"No connection {env}/{label} in {ITEMS_FILE}.")
        path = _backup_path(secrets_path, env, label, entry["item_id"])
        if not path.exists():
            _write_backup(secrets_path, env, label, entry)
            return True
        _checked_backup_dir(secrets_path)
        check_secure(path)
        try:
            backup = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BackupMismatchError(f"{path.name} can't be read ({type(exc).__name__}); not replaced.") from exc
        expected = (env, label, entry["access_token"], entry["item_id"])
        if not isinstance(backup, dict) or tuple(backup.get(k) for k in ("env", "label", "access_token", "item_id")) != expected:
            raise BackupMismatchError(f"{path.name} doesn't hold this connection's token and item; not replaced.")
        return False


def _now() -> str:
    """Current UTC time as ISO 8601, to the second (for created_at fields)."""
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def save_item(secrets_path: Path, env: str, label: str, *, access_token: str, item_id: str,
              institution: str | None = None) -> None:
    """Add a connection to items.json, then write its read-only backup. Refuses an existing label."""
    with _items_lock(secrets_path):
        data = _read_items(secrets_path)
        if label in data.get(env, {}):
            raise RuntimeError(f"A connection {env}/{label} already exists; refusing to overwrite its token.")
        entry = {"access_token": access_token, "item_id": item_id, "institution": institution, "created_at": _now()}
        data.setdefault(env, {})[label] = entry
        _write_items(secrets_path, data)
        _write_backup(secrets_path, env, label, entry)


def save_item_safely(secrets_path: Path, env: str, label: str, *, access_token: str, item_id: str,
                     institution: str | None = None) -> Path:
    """save_item(), then read the token back and compare. On any failure (Ctrl+C included) write an emergency
    RECOVERY file (600) instead. Returns the file now holding the token; raises TokenNotSavedError, carrying the
    token, only if both writes fail."""
    try:
        save_item(secrets_path, env, label, access_token=access_token, item_id=item_id, institution=institution)
        if access_token_from(secrets_path / ITEMS_FILE, env, label) != access_token:
            raise RuntimeError("read-back mismatch")
        return secrets_path / ITEMS_FILE
    except BaseException as first:  # noqa: BLE001 -- incl. KeyboardInterrupt: always try the emergency copy
        stamp = utc_stamp(dt.datetime.now(dt.timezone.utc))
        rescue = secrets_path / f"{RECOVERY_PREFIX}{env}-{label}-{stamp}-{secrets.token_hex(4)}.json"
        try:
            _write_new_private(rescue, {"env": env, "label": label, "access_token": access_token,
                                        "item_id": item_id, "institution": institution, "created_at": _now(),
                                        "error": repr(first)})
        except Exception as second:  # noqa: BLE001
            raise TokenNotSavedError(
                f"Could not save the access token ({first!r}, then {second!r}). Keep this exception: its "
                "access_token and item_id attributes hold the token.",
                access_token=access_token, item_id=item_id,
            ) from first
        if isinstance(first, KeyboardInterrupt):
            raise
        return rescue


def _write_new_private(path: Path, data: dict) -> None:
    """Create a new file (600), complete or not at all, that must not exist yet: never replaces an earlier file."""
    check_secure(path.parent, is_dir=True)
    publish_new_file(path, json.dumps(data, indent=2), 0o600)


def access_token_from(path: Path, env: str, label: str) -> str:
    """Token read back from a file that holds it: items.json ({env: {label: {...}}}) or a RECOVERY file."""
    check_secure(path.parent, is_dir=True)
    check_secure(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if path.name == ITEMS_FILE:
        return data[env][label]["access_token"]
    if (data.get("env"), data.get("label")) != (env, label):
        raise RuntimeError(f"{path.name} is not for {env}/{label}.")
    return data["access_token"]


def restore_from_backup(secrets_path: Path, env: str, label: str) -> None:
    """Put a token back into items.json from its write-once backup (only if items.json lacks it)."""
    with _items_lock(secrets_path):
        if has_item(secrets_path, env, label):
            raise RuntimeError(f"{env}/{label} is already in {ITEMS_FILE}; nothing to restore.")
        matches = _backups(secrets_path, env, label)
        if len(matches) != 1:
            raise RuntimeError(f"Expected exactly one backup for {env}/{label}, found {[m.name for m in matches]}.")
        check_secure(matches[0])
        backup = json.loads(matches[0].read_text(encoding="utf-8"))
        if (backup.get("env"), backup.get("label")) != (env, label):
            raise RuntimeError(f"{matches[0].name} says it is for {backup.get('env')}/{backup.get('label')}.")
        data = _read_items(secrets_path)
        fields = ("access_token", "item_id", "institution", "created_at")
        data.setdefault(env, {})[label] = {k: backup.get(k) for k in fields}
        _write_items(secrets_path, data)


def save_from_recovery(secrets_path: Path, env: str, label: str) -> dict:
    """Move a token that only made it to a RECOVERY file into items.json (with its backup), without any Plaid call.
    The recovery files are left in place. Returns the saved metadata (no token)."""
    if has_item(secrets_path, env, label):
        raise RuntimeError(f"{env}/{label} is already in {ITEMS_FILE}; nothing to recover.")
    files = _recoveries(secrets_path, env, label)
    entries = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    if not entries or len({(e["access_token"], e["item_id"]) for e in entries}) != 1:
        raise RuntimeError(f"Expected recovery files holding one token for {env}/{label}, found "
                           f"{[p.name for p in files]}.")
    entry = entries[0]
    save_item(secrets_path, env, label, access_token=entry["access_token"], item_id=entry["item_id"],
              institution=entry.get("institution"))
    return item_summary(secrets_path, env, label)


# --- Pending Link session: survives a crash between sign-in and token exchange ------------------------------------


def save_pending_link(secrets_path: Path, env: str, label: str, link_token: str) -> None:
    """Record the Link session of a link in progress, before anyone signs in. One at a time: replaces any earlier
    one (start_link first checks that the earlier one holds no completed sign-in)."""
    _write_private(secrets_path / PENDING_FILE,
                   {"env": env, "label": label, "link_token": link_token, "created_at": _now()})


def pending_link(secrets_path: Path) -> dict | None:
    """The pending Link session ({env, label, link_token, created_at}) or None. The link token is not an access
    token, but it can still be used to sign in: don't display it."""
    check_secure(secrets_path, is_dir=True)
    path = secrets_path / PENDING_FILE
    if not path.exists():
        return None
    check_secure(path)
    return json.loads(path.read_text(encoding="utf-8"))


def clear_pending_link(secrets_path: Path) -> None:
    """Forget the pending Link session (link finished, or sign-in abandoned). Doing it when there is none is fine."""
    (secrets_path / PENDING_FILE).unlink(missing_ok=True)
    fsync_dir(secrets_path)
