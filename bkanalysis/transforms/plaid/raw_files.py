"""Raw Plaid files: the file format shared by `bkfeed` (which writes it) and the `bkanalysis` Plaid source (which
reads it). Read-only: no network, no secrets, no writing. `bkanalysis` never imports `bkfeed`; `bkfeed` imports this
module for the format, so it is defined in one place.

One folder per connection per fetch, append-only:

    $PLAID_PATH/<env>/<label>/<YYYYMMDDTHHMMSSZ>/
        transactions_sync.json   every /transactions/sync page of the fetch, verbatim, in order
        accounts_get.json        /accounts/get
        item_get.json            /item/get
        manifest.json            fetch metadata, including cursor_before / cursor_after (written last)

A folder is built under a hidden temporary name and renamed when complete, so a folder without a dot prefix is
always complete. Folders are never edited or deleted. Folder names are UTC times, so sorting them by name gives the
order to replay them in.

Why keep the responses verbatim and forever: replaying every folder in order rebuilds the current transactions at any
time, so a lost output or a changed transform never needs Plaid again, and history a bank no longer serves (Capital
One keeps only ~90 days) is not lost.
"""

from __future__ import annotations

import json
from pathlib import Path

# The files of one fetch folder.
TRANSACTIONS_FILE = "transactions_sync.json"  # every /transactions/sync page of the fetch, verbatim, in order
ACCOUNTS_FILE = "accounts_get.json"  # /accounts/get
ITEM_FILE = "item_get.json"  # /item/get
MANIFEST = "manifest.json"  # written last: a folder with a manifest is complete


def connection_dir(plaid_path: Path, env: str, label: str) -> Path:
    """Folder holding every fetch of one connection: <plaid_path>/<env>/<label>."""
    return plaid_path / env / label


def list_fetches(conn_dir: Path) -> list[Path]:
    """Complete fetch folders of a connection, oldest first (the order to replay them in).

    Skipped: hidden folders (a fetch still being written, or one left by a crash) and folders without a manifest."""
    if not conn_dir.is_dir():
        return []
    return sorted(p for p in conn_dir.iterdir() if p.is_dir() and not p.name.startswith(".") and (p / MANIFEST).exists())


def read_manifest(fetch_dir: Path) -> dict:
    """The fetch's metadata: time, cursors before/after, counts, accounts, request IDs, SDK and API versions."""
    return json.loads((fetch_dir / MANIFEST).read_text(encoding="utf-8"))


def read_item(fetch_dir: Path) -> dict:
    """The fetch's /item/get response: the connection's error, consent expiry and Plaid's update status."""
    return json.loads((fetch_dir / ITEM_FILE).read_text(encoding="utf-8"))
