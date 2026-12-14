"""Secrets folder: Plaid credentials (`.env`) and access tokens (`items.json`). Read side only for now.

Layout of the secrets folder (local disk, directory 700, files 600):

    .env           PLAID_CLIENT_ID, PLAID_SECRET_SANDBOX, PLAID_SECRET_PRODUCTION
    items.json     {env: {label: {"access_token": ..., "item_id": ..., "institution": ..., "created_at": ...}}}
    token-backups/ write-once copies of each token (written by `link`, not implemented yet)

Rules:
- Every secrets file is checked before use: owned by the current user, no group/other access, not a symlink, not on
  a network filesystem.
- Secrets are read into memory only (never exported to os.environ), and nothing here returns a secret for display.
- The environment is always passed explicitly: the Plaid SDK defaults to PRODUCTION.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from dotenv import dotenv_values
from plaid import Plaid, PlaidEnvironment

PLAID_ENVIRONMENTS = {"sandbox": PlaidEnvironment.SANDBOX, "production": PlaidEnvironment.PRODUCTION}
SECRET_KEYS = {"sandbox": "PLAID_SECRET_SANDBOX", "production": "PLAID_SECRET_PRODUCTION"}
API_VERSION = "2020-09-14"
NETWORK_FS = {"nfs", "nfs4", "cifs", "smb3", "smbfs", "fuse.sshfs", "9p"}


class InsecureSecretsError(RuntimeError):
    pass


class MissingSecretError(RuntimeError):
    pass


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


def _credentials(secrets_path: Path) -> dict[str, str]:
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


def _read_items(secrets_path: Path) -> dict:
    check_secure(secrets_path, is_dir=True)
    items_file = secrets_path / "items.json"
    if not items_file.exists():
        return {}
    check_secure(items_file)
    return json.loads(items_file.read_text(encoding="utf-8"))


def has_item(secrets_path: Path, env: str, label: str) -> bool:
    return label in _read_items(secrets_path).get(env, {})


def access_token(secrets_path: Path, env: str, label: str) -> str:
    """Token for an API call. Pass it straight to the client; never display or log it."""
    items = _read_items(secrets_path).get(env, {})
    if label not in items:
        raise KeyError(f"No access token for {env}/{label} in {secrets_path / 'items.json'} (link it first).")
    return items[label]["access_token"]


def item_summary(secrets_path: Path, env: str, label: str) -> dict:
    """Stored metadata for a connection, without the token."""
    entry = _read_items(secrets_path).get(env, {}).get(label, {})
    return {k: v for k, v in entry.items() if k not in ("access_token", "cursor")}
