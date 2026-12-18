"""Tests for the data root (BK_DATA_ROOT): relative config paths resolved against it, absolute ones and runs without
it unchanged."""

import configparser
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from bkanalysis.config import config_helper as ch
from bkanalysis.managers import DataManager
from bkanalysis.market.market_loader import MarketLoader
from bkanalysis.transforms import master_transform
from bkanalysis.transforms.plaid import merge_plaid

TESTS = Path(__file__).parent
TEST_DATA = TESTS.parent / "test_data"


@pytest.fixture
def no_root(monkeypatch):
    monkeypatch.delenv(ch.DATA_ROOT_ENV, raising=False)


@pytest.fixture
def root(monkeypatch, tmp_path):
    monkeypatch.setenv(ch.DATA_ROOT_ENV, str(tmp_path))
    return tmp_path


class TestResolve:
    def test_without_root_paths_are_unchanged(self, no_root):
        assert ch.data_root() is None
        assert ch.resolve("input/statements") == "input/statements"

    def test_empty_root_counts_as_unset(self, monkeypatch):
        monkeypatch.setenv(ch.DATA_ROOT_ENV, "")
        assert ch.data_root() is None
        assert ch.resolve("a/b.csv") == "a/b.csv"

    def test_relative_path_is_joined_to_the_root(self, root):
        assert ch.resolve("input/mapping/MemoMapping.csv") == os.path.join(str(root), "input/mapping/MemoMapping.csv")

    def test_absolute_path_is_unchanged(self, root, tmp_path):
        absolute = str(tmp_path / "elsewhere.csv")
        assert ch.resolve(absolute) == absolute

    def test_accepts_path_objects(self, root):
        assert ch.resolve(Path("x.csv")) == os.path.join(str(root), "x.csv")


class TestConfigSource:
    def test_default_is_relative_to_the_working_directory_without_root(self, no_root):
        assert ch.config_source() == "config/config.ini"

    def test_default_is_under_the_root(self, root):
        assert ch.config_source() == os.path.join(str(root), "config/config.ini")

    def test_follows_a_patched_source(self, root):
        with patch("bkanalysis.config.config_helper.source", "/abs/config.ini"):
            assert ch.config_source() == "/abs/config.ini"

    def test_data_manager_reads_the_config_under_the_root(self, root):
        (root / "config").mkdir()
        (root / "config" / "config.ini").write_text("[IO]\nfolder_lake = input/statements\n")
        dm = DataManager()
        assert dm.config["IO"]["folder_lake"] == "input/statements"


class TestGetPath:
    def test_folder_root_then_data_root(self, root):
        section = {"folder_root": "input", "path_map": "mapping/MemoMapping.csv"}
        assert ch.get_path(section, "path_map") == os.path.join(str(root), "input", "mapping/MemoMapping.csv")

    def test_without_folder_root(self, root):
        expected = os.path.join(str(root), "input/plaid/production")
        assert ch.get_path({"folder": "input/plaid/production"}, "folder") == expected

    def test_absolute_value_ignores_folder_root_and_data_root(self, root, tmp_path):
        absolute = str(tmp_path / "Mapping" / "MemoMapping.csv")
        assert ch.get_path({"folder_root": "input", "path_map": absolute}, "path_map") == absolute

    def test_without_root_unchanged(self, no_root):
        assert ch.get_path({"folder_root": "/data", "path_map": "m.csv"}, "path_map") == os.path.join("/data", "m.csv")
        assert ch.get_path({"path_map": "m.csv"}, "path_map") == "m.csv"


def _test_config():
    """The unit-test config as written in tests/unit/config.ini: relative paths, no folder_root."""
    config = configparser.ConfigParser()
    assert config.read(TESTS / "config.ini")
    return config


class TestUsers:
    def test_loader_finds_the_lake_under_the_root(self, monkeypatch, config):
        """Same statements whether the folder is given by [IO] folder_root (as the other tests do) or by the root."""
        expected = master_transform.Loader(config).load_all()
        monkeypatch.setenv(ch.DATA_ROOT_ENV, str(TEST_DATA))
        cfg = _test_config()
        assert "folder_root" not in cfg["IO"]
        df = master_transform.Loader(cfg).load_all()
        assert len(df) == len(expected) > 0
        assert sorted(df.SourceFile.unique()) == sorted(expected.SourceFile.unique())

    def test_plaid_folder_is_resolved(self, root):
        with pytest.raises(FileNotFoundError, match=str(root)):
            merge_plaid.load_all({"folder": "input/plaid/production", "accounts": "{}"})

    def test_market_file_source_is_resolved(self, root):
        cfg = configparser.ConfigParser()
        cfg["Market"] = {"source_map": "{'IVGE': ('FILE', 'input/statements/ubs-pension/IVGE.csv')}"}
        loader = MarketLoader(cfg)
        with patch.object(MarketLoader, "get_history_from_file", return_value={}) as read:
            loader.get_history("IVGE", "10y")
        read.assert_called_once_with(os.path.join(str(root), "input/statements/ubs-pension/IVGE.csv"))

    def test_nutmeg_activity_path_is_resolved(self, root):
        cfg = configparser.ConfigParser()
        cfg["Market"] = {"source_map": "{}", "source_from_nutmeg": "['CSP1']"}
        cfg["Nutmeg"] = {"path_activity": "input/statements/nutmeg/activity.csv"}
        assert MarketLoader(cfg).nutmeg_path == os.path.join(str(root), "input/statements/nutmeg/activity.csv")
