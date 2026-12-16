"""bkfeed.secret_store: secrets folder checks, credentials, token store (fake secrets in a temporary folder)."""

import json
import os

import pytest

pytest.importorskip("plaid")  # bkfeed's optional dependency: pip install .[feed]

from bkfeed import secret_store  # noqa: E402

FAKE_TOKEN = "access-sandbox-00000000-test"


@pytest.fixture
def secrets(tmp_path, monkeypatch):
    monkeypatch.setattr(secret_store, "_fs_type", lambda path: "ext4")
    folder = tmp_path / "secrets"
    folder.mkdir(mode=0o700)
    env = folder / ".env"
    env.write_text("PLAID_CLIENT_ID=client\nPLAID_SECRET_SANDBOX=sandbox-secret\nPLAID_SECRET_PRODUCTION=\n")
    env.chmod(0o600)
    items = folder / "items.json"
    items.write_text(json.dumps({"sandbox": {"bank-a": {"access_token": FAKE_TOKEN, "item_id": "item-1",
                                                        "institution": "Bank A"}}}))
    items.chmod(0o600)
    return folder


def test_masked():
    assert secret_store.masked(None) == "<missing>"
    assert secret_store.masked("abcd") == "<set, 4 chars>"


def test_check_secure_accepts_private_files(secrets):
    secret_store.check_secure(secrets, is_dir=True)
    secret_store.check_secure(secrets / ".env")


def test_check_secure_refuses_loose_permissions(secrets):
    (secrets / ".env").chmod(0o644)
    with pytest.raises(secret_store.InsecureSecretsError, match="chmod 600"):
        secret_store.check_secure(secrets / ".env")


def test_check_secure_refuses_symlink(secrets, tmp_path):
    link = tmp_path / "link"
    os.symlink(secrets / ".env", link)
    with pytest.raises(secret_store.InsecureSecretsError, match="symlink"):
        secret_store.check_secure(link)


def test_check_secure_refuses_network_filesystem(secrets, monkeypatch):
    monkeypatch.setattr(secret_store, "_fs_type", lambda path: "nfs4")
    with pytest.raises(secret_store.InsecureSecretsError, match="network filesystem"):
        secret_store.check_secure(secrets / ".env")


def test_check_secure_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        secret_store.check_secure(tmp_path / "absent")


def test_make_client_sandbox(secrets):
    client = secret_store.make_client(secrets, "sandbox")
    assert client is not None


def test_make_client_refuses_production_without_secret(secrets):
    with pytest.raises(secret_store.MissingSecretError, match="on purpose"):
        secret_store.make_client(secrets, "production")


def test_make_client_missing_client_id(secrets):
    (secrets / ".env").write_text("PLAID_SECRET_SANDBOX=s\n")
    with pytest.raises(secret_store.MissingSecretError, match="client_id <missing>"):
        secret_store.make_client(secrets, "sandbox")


def test_make_client_unknown_env(secrets):
    with pytest.raises(ValueError):
        secret_store.make_client(secrets, "development")


def test_error_messages_never_contain_secrets(secrets):
    (secrets / ".env").write_text("PLAID_CLIENT_ID=\nPLAID_SECRET_SANDBOX=very-secret-value\n")
    with pytest.raises(secret_store.MissingSecretError) as exc:
        secret_store.make_client(secrets, "sandbox")
    assert "very-secret-value" not in str(exc.value)


def test_token_store(secrets, tmp_path):
    assert secret_store.has_item(secrets, "sandbox", "bank-a")
    assert not secret_store.has_item(secrets, "production", "bank-a")
    assert secret_store.access_token(secrets, "sandbox", "bank-a") == FAKE_TOKEN
    with pytest.raises(KeyError, match="link it first"):
        secret_store.access_token(secrets, "sandbox", "bank-z")
    summary = secret_store.item_summary(secrets, "sandbox", "bank-a")
    assert summary == {"item_id": "item-1", "institution": "Bank A"}  # no token
    empty = tmp_path / "empty"
    empty.mkdir(mode=0o700)
    assert not secret_store.has_item(empty, "sandbox", "bank-a")


def test_token_store_refuses_loose_items_file(secrets):
    (secrets / "items.json").chmod(0o644)
    with pytest.raises(secret_store.InsecureSecretsError):
        secret_store.access_token(secrets, "sandbox", "bank-a")


def test_token_store_refuses_loose_folder(secrets):
    secrets.chmod(0o755)
    with pytest.raises(secret_store.InsecureSecretsError, match="chmod 700"):
        secret_store.access_token(secrets, "sandbox", "bank-a")


# --- write side (used by bkfeed.link) -------------------------------------------------------------------------------


def test_save_item_adds_and_backs_up(secrets):
    secret_store.save_item(secrets, "production", "chase", access_token="access-production-1", item_id="item-2",
                    institution="Chase")
    assert secret_store.access_token(secrets, "production", "chase") == "access-production-1"
    assert secret_store.access_token(secrets, "sandbox", "bank-a") == FAKE_TOKEN  # existing token untouched
    assert (secrets / "items.json").stat().st_mode & 0o777 == 0o600
    backup = secrets / "token-backups" / "production-chase-item-2.json"
    assert backup.stat().st_mode & 0o777 == 0o400
    assert json.loads(backup.read_text())["access_token"] == "access-production-1"


def test_save_item_refuses_existing_label(secrets):
    with pytest.raises(RuntimeError, match="already exists"):
        secret_store.save_item(secrets, "sandbox", "bank-a", access_token="other", item_id="x")
    assert secret_store.access_token(secrets, "sandbox", "bank-a") == FAKE_TOKEN


def test_write_items_refuses_to_drop_or_change_a_token(secrets):
    with pytest.raises(RuntimeError, match="remove or change"):
        secret_store._write_items(secrets, {})
    with pytest.raises(RuntimeError, match="remove or change"):
        secret_store._write_items(secrets, {"sandbox": {"bank-a": {"access_token": "changed", "item_id": "item-1"}}})
    assert secret_store.access_token(secrets, "sandbox", "bank-a") == FAKE_TOKEN


def test_save_item_safely_writes_recovery_file(secrets, monkeypatch):
    monkeypatch.setattr(secret_store, "save_item", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    path = secret_store.save_item_safely(secrets, "production", "chase", access_token="access-production-1", item_id="i")
    assert path.name.startswith("RECOVERY-production-chase-")
    assert path.stat().st_mode & 0o777 == 0o600
    assert json.loads(path.read_text())["access_token"] == "access-production-1"


def test_save_item_safely_keeps_token_when_everything_fails(secrets, monkeypatch):
    monkeypatch.setattr(secret_store, "save_item", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    monkeypatch.setattr(secret_store, "_write_new_private", lambda *a, **k: (_ for _ in ()).throw(OSError("still full")))
    with pytest.raises(secret_store.TokenNotSavedError) as err:
        secret_store.save_item_safely(secrets, "production", "chase", access_token="access-production-1", item_id="i")
    assert err.value.access_token == "access-production-1"
    assert "access-production-1" not in str(err.value)


def test_restore_from_backup(secrets):
    secret_store.save_item(secrets, "production", "chase", access_token="access-production-1", item_id="item-2")
    data = json.loads((secrets / "items.json").read_text())
    del data["production"]
    (secrets / "items.json").write_text(json.dumps(data))  # simulate a lost entry (bypassing the guard)
    secret_store.restore_from_backup(secrets, "production", "chase")
    assert secret_store.access_token(secrets, "production", "chase") == "access-production-1"
    with pytest.raises(RuntimeError, match="already in"):
        secret_store.restore_from_backup(secrets, "production", "chase")


def test_list_items_and_token_locations_hide_tokens(secrets):
    secret_store.save_item(secrets, "production", "chase", access_token="access-production-1", item_id="item-2")
    rows = secret_store.list_items(secrets)
    assert {(r["env"], r["label"], r["backup"]) for r in rows} == {("sandbox", "bank-a", False),
                                                                   ("production", "chase", True)}
    assert "access" not in json.dumps(rows)
    assert secret_store.token_locations(secrets, "production", "chase") == [
        "items.json", "token-backups/production-chase-item-2.json"]
    assert secret_store.token_locations(secrets, "production", "nope") == []


def test_pending_link_round_trip(secrets):
    assert secret_store.pending_link(secrets) is None
    secret_store.save_pending_link(secrets, "production", "chase", "link-1")
    assert secret_store.pending_link(secrets)["label"] == "chase"
    secret_store.clear_pending_link(secrets)
    assert secret_store.pending_link(secrets) is None


def test_init_secrets_dir_never_overwrites(tmp_path, secrets):
    fresh = tmp_path / "fresh"
    secret_store.init_secrets_dir(fresh)
    assert (fresh / ".env").stat().st_mode & 0o777 == 0o600
    assert "PLAID_SECRET_PRODUCTION=" in (fresh / ".env").read_text()
    before = (secrets / ".env").read_text()
    secret_store.init_secrets_dir(secrets)
    assert (secrets / ".env").read_text() == before


def test_credentials_status_is_masked(secrets):
    status = secret_store.credentials_status(secrets)
    assert status == {"PLAID_CLIENT_ID": "<set, 6 chars>", "PLAID_SECRET_SANDBOX": "<set, 14 chars>",
                      "PLAID_SECRET_PRODUCTION": "<missing>"}


def test_recovery_files_never_replace_each_other(secrets, monkeypatch):
    monkeypatch.setattr(secret_store, "save_item", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    first = secret_store.save_item_safely(secrets, "production", "chase", access_token="access-production-1", item_id="i")
    second = secret_store.save_item_safely(secrets, "production", "chase", access_token="access-production-2", item_id="j")
    assert first != second
    assert secret_store.access_token_from(first, "production", "chase") == "access-production-1"
    assert secret_store.access_token_from(second, "production", "chase") == "access-production-2"


def test_restore_ignores_backup_of_a_longer_label(secrets):
    secret_store.save_item(secrets, "production", "bank-a", access_token="access-production-1", item_id="item2")
    with pytest.raises(RuntimeError, match="exactly one backup"):
        secret_store.restore_from_backup(secrets, "production", "bank")


def test_backup_folder_symlink_is_refused(secrets, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    os.symlink(elsewhere, secrets / "token-backups")
    with pytest.raises(secret_store.InsecureSecretsError, match="symlink"):
        secret_store.save_item(secrets, "production", "chase", access_token="access-production-1", item_id="item2")
    with pytest.raises(secret_store.InsecureSecretsError, match="symlink"):
        secret_store.token_locations(secrets, "production", "chase")


def test_init_secrets_dir_refuses_symlink(secrets, tmp_path):
    link_path = tmp_path / "secrets-link"
    os.symlink(secrets, link_path)
    with pytest.raises(secret_store.InsecureSecretsError, match="symlink"):
        secret_store.init_secrets_dir(link_path)


def test_concurrent_saves_keep_both(secrets):
    import threading

    errors = []

    def save(label):
        try:
            secret_store.save_item(secrets, "production", label, access_token=f"access-production-{label}", item_id=label)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=save, args=(f"bank{i}",)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert {f"bank{i}" for i in range(8)} <= {r["label"] for r in secret_store.list_items(secrets)}


def test_init_secrets_dir_refuses_loose_existing_folder_without_changing_it(tmp_path, monkeypatch):
    monkeypatch.setattr(secret_store, "_fs_type", lambda path: "ext4")
    loose = tmp_path / "loose"
    loose.mkdir()
    loose.chmod(0o755)
    with pytest.raises(secret_store.InsecureSecretsError, match="chmod 700"):
        secret_store.init_secrets_dir(loose)
    assert loose.stat().st_mode & 0o777 == 0o755
    assert not (loose / ".env").exists()


def test_backup_write_leaves_no_temporary_file_and_is_never_replaced(secrets):
    secret_store.save_item(secrets, "sandbox", "bank", access_token="access-sandbox-1", item_id="item1")
    folder = secrets / secret_store.BACKUP_DIR
    assert [p.name for p in folder.iterdir()] == ["sandbox-bank-item1.json"]
    with pytest.raises(FileExistsError):
        secret_store._write_backup(secrets, "sandbox", "bank", {"access_token": "access-sandbox-2",
                                                                    "item_id": "item1"})
    assert [p.name for p in folder.iterdir()] == ["sandbox-bank-item1.json"]


def test_unreadable_backup_counts_only_for_its_own_label(secrets):
    secret_store.save_item(secrets, "sandbox", "bank", access_token="access-sandbox-1", item_id="item1")
    broken = secrets / secret_store.BACKUP_DIR / "sandbox-bank-b-item2.json"
    broken.write_text('{"env": "sand')  # cut short by a crash
    broken.chmod(0o400)
    assert secret_store.has_backup(secrets, "sandbox", "bank")  # not blocked by bank-b's broken file
    assert secret_store.token_locations(secrets, "sandbox", "bank-b") == ["token-backups/sandbox-bank-b-item2.json"]


def test_ensure_backup(secrets):
    secret_store.save_item(secrets, "sandbox", "bank", access_token="access-sandbox-1", item_id="item1")
    assert secret_store.ensure_backup(secrets, "sandbox", "bank") is False  # already there
    backup = secrets / secret_store.BACKUP_DIR / "sandbox-bank-item1.json"
    backup.chmod(0o600)
    backup.unlink()
    assert secret_store.ensure_backup(secrets, "sandbox", "bank") is True
    assert json.loads(backup.read_text())["access_token"] == "access-sandbox-1"
    with pytest.raises(KeyError):
        secret_store.ensure_backup(secrets, "sandbox", "nope")


@pytest.mark.parametrize("content", ['{"env": "sand', json.dumps({"env": "sandbox", "label": "bank",
                                                                   "access_token": "access-sandbox-OTHER",
                                                                   "item_id": "item1"})])
def test_ensure_backup_never_replaces_a_damaged_or_mismatched_backup(secrets, content):
    secret_store.save_item(secrets, "sandbox", "bank", access_token="access-sandbox-1", item_id="item1")
    backup = secrets / secret_store.BACKUP_DIR / "sandbox-bank-item1.json"
    backup.chmod(0o600)
    backup.write_text(content)
    backup.chmod(0o400)
    with pytest.raises(secret_store.BackupMismatchError, match="not replaced"):
        secret_store.ensure_backup(secrets, "sandbox", "bank")
    assert backup.read_text() == content


def test_ensure_backup_refuses_a_symlinked_backup_folder(secrets, tmp_path):
    secret_store.save_item(secrets, "sandbox", "bank", access_token="access-sandbox-1", item_id="item1")
    folder = secrets / secret_store.BACKUP_DIR
    outside = tmp_path / "outside"
    folder.rename(outside)
    folder.symlink_to(outside)
    with pytest.raises(secret_store.InsecureSecretsError, match="symlink"):
        secret_store.ensure_backup(secrets, "sandbox", "bank")


def test_interrupted_recovery_write_leaves_no_partial_file(secrets, monkeypatch):
    from bkfeed import file_utils

    real_create = file_utils.create_file

    def interrupted(path, text, mode):
        real_create(path, text[:10], mode)  # the temporary file is cut short...
        raise KeyboardInterrupt

    monkeypatch.setattr(secret_store, "save_item", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    monkeypatch.setattr(file_utils, "create_file", interrupted)
    with pytest.raises(KeyboardInterrupt):
        secret_store.save_item_safely(secrets, "sandbox", "bank", access_token="access-sandbox-1", item_id="item1")
    assert not list(secrets.glob("RECOVERY-*")) and not list(secrets.glob(".RECOVERY-*"))  # ...and removed
