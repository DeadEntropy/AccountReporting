"""bkfeed.store: secrets folder checks, credentials, token store (fake secrets in a temporary folder)."""

import json
import os

import pytest

pytest.importorskip("plaid")  # bkfeed's optional dependency: pip install .[feed]

from bkfeed import store  # noqa: E402

FAKE_TOKEN = "access-sandbox-00000000-test"


@pytest.fixture
def secrets(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "_fs_type", lambda path: "ext4")
    folder = tmp_path / "secrets"
    folder.mkdir(mode=0o700)
    env = folder / ".env"
    env.write_text("PLAID_CLIENT_ID=client\nPLAID_SECRET_SANDBOX=sandbox-secret\nPLAID_SECRET_PRODUCTION=\n")
    env.chmod(0o600)
    items = folder / "items.json"
    items.write_text(json.dumps({"sandbox": {"bank-a": {"access_token": FAKE_TOKEN, "item_id": "item-1",
                                                        "institution": "Bank A", "cursor": "old"}}}))
    items.chmod(0o600)
    return folder


def test_masked():
    assert store.masked(None) == "<missing>"
    assert store.masked("abcd") == "<set, 4 chars>"


def test_check_secure_accepts_private_files(secrets):
    store.check_secure(secrets, is_dir=True)
    store.check_secure(secrets / ".env")


def test_check_secure_refuses_loose_permissions(secrets):
    (secrets / ".env").chmod(0o644)
    with pytest.raises(store.InsecureSecretsError, match="chmod 600"):
        store.check_secure(secrets / ".env")


def test_check_secure_refuses_symlink(secrets, tmp_path):
    link = tmp_path / "link"
    os.symlink(secrets / ".env", link)
    with pytest.raises(store.InsecureSecretsError, match="symlink"):
        store.check_secure(link)


def test_check_secure_refuses_network_filesystem(secrets, monkeypatch):
    monkeypatch.setattr(store, "_fs_type", lambda path: "nfs4")
    with pytest.raises(store.InsecureSecretsError, match="network filesystem"):
        store.check_secure(secrets / ".env")


def test_check_secure_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        store.check_secure(tmp_path / "absent")


def test_make_client_sandbox(secrets):
    client = store.make_client(secrets, "sandbox")
    assert client is not None


def test_make_client_refuses_production_without_secret(secrets):
    with pytest.raises(store.MissingSecretError, match="on purpose"):
        store.make_client(secrets, "production")


def test_make_client_missing_client_id(secrets):
    (secrets / ".env").write_text("PLAID_SECRET_SANDBOX=s\n")
    with pytest.raises(store.MissingSecretError, match="client_id <missing>"):
        store.make_client(secrets, "sandbox")


def test_make_client_unknown_env(secrets):
    with pytest.raises(ValueError):
        store.make_client(secrets, "development")


def test_error_messages_never_contain_secrets(secrets):
    (secrets / ".env").write_text("PLAID_CLIENT_ID=\nPLAID_SECRET_SANDBOX=very-secret-value\n")
    with pytest.raises(store.MissingSecretError) as exc:
        store.make_client(secrets, "sandbox")
    assert "very-secret-value" not in str(exc.value)


def test_token_store(secrets, tmp_path):
    assert store.has_item(secrets, "sandbox", "bank-a")
    assert not store.has_item(secrets, "production", "bank-a")
    assert store.access_token(secrets, "sandbox", "bank-a") == FAKE_TOKEN
    with pytest.raises(KeyError, match="link it first"):
        store.access_token(secrets, "sandbox", "bank-z")
    summary = store.item_summary(secrets, "sandbox", "bank-a")
    assert summary == {"item_id": "item-1", "institution": "Bank A"}  # no token, no cursor
    empty = tmp_path / "empty"
    empty.mkdir(mode=0o700)
    assert not store.has_item(empty, "sandbox", "bank-a")


def test_token_store_refuses_loose_items_file(secrets):
    (secrets / "items.json").chmod(0o644)
    with pytest.raises(store.InsecureSecretsError):
        store.access_token(secrets, "sandbox", "bank-a")


def test_token_store_refuses_loose_folder(secrets):
    secrets.chmod(0o755)
    with pytest.raises(store.InsecureSecretsError, match="chmod 700"):
        store.access_token(secrets, "sandbox", "bank-a")
