"""Tests for master_transform.Loader."""
import os
import pytest

from bkanalysis.transforms import master_transform


class TestLoad:
    """Tests for loading and validating data transforms."""

    def test_exists_config(self, config_path):
        """Verify configuration file exists at expected location."""
        assert os.path.exists(config_path), f"Config path is not valid: {os.path.abspath(config_path)}"

    def test_get_config(self, config):
        """Verify configuration was successfully loaded."""
        assert config is not None, "Did not successfully read the config."

    def test_get_config_elt(self, config):
        """Verify IO section exists in configuration."""
        assert "IO" in config, "IO is not in config."

    def test_transform_get_config_elt(self, master_transform_loader):
        """Verify master transform loader has correct config elements."""
        assert "IO" in master_transform_loader.config
        assert "folder_lake" in master_transform_loader.config["IO"]

    def test_transform_get_files(self, master_transform_loader):
        """Verify files are found in lake directory."""
        assert "folder_root" in master_transform_loader.config["IO"]
        files = master_transform_loader.get_files(
            master_transform_loader.config["IO"]["folder_lake"],
            master_transform_loader.config["IO"]["folder_root"]
        )
        assert len(files) > 0, "no files where found"

    def test_transform_load(self, master_transform_loader):
        """Verify data loads successfully."""
        df = master_transform_loader.load_all()
        assert len(df) > 0, "empty DataFrame loaded."

    def test_transform_load_check_nan(self, master_transform_loader):
        """Verify loaded data contains no NaN values."""
        df = master_transform_loader.load_all()
        assert df.isnull().sum().sum() == 0, "Loaded DataFrame contains NaN."


class TestStrictLoading:
    """Loader(strict=True), for unattended builds: a statement that fails to load is an error, not a printed line."""

    def lake(self, config, tmp_path, *broken):
        import configparser
        import shutil

        lake = tmp_path / "Lake"
        lake.mkdir()
        shutil.copy(master_transform.ch.get_path(config["IO"], "folder_lake") + "/barclays.csv", lake / "barclays.csv")
        for name in broken:
            (lake / name).write_text("not,a,statement\n1,2,3\n", encoding="utf-8")
        parser = configparser.ConfigParser()
        parser.read_dict({s: dict(config.items(s, raw=True)) for s in config.sections()})
        parser["IO"]["folder_root"] = str(tmp_path)
        parser["IO"]["folder_lake"] = "Lake"
        return parser

    def test_default_skips_a_failing_file(self, config, tmp_path, capsys):
        df = master_transform.Loader(self.lake(config, tmp_path, "broken.csv"), include_market=False).load_all()
        assert set(df.SourceFile) == {"barclays.csv"}
        assert "broken.csv generated an exception" in capsys.readouterr().out

    def test_strict_names_every_failing_file(self, config, tmp_path):
        loader = master_transform.Loader(self.lake(config, tmp_path, "b1.csv", "b2.csv"), include_market=False,
                                         strict=True)
        with pytest.raises(ValueError, match=r"2 statement file\(s\) failed to load: b1.csv: .*; b2.csv: "):
            loader.load_all()

    def test_strict_loads_a_clean_lake(self, config, tmp_path):
        loader = master_transform.Loader(self.lake(config, tmp_path), include_market=False, strict=True)
        assert set(loader.load_all().SourceFile) == {"barclays.csv"}

    def test_strict_refuses_an_empty_lake(self, config, tmp_path):
        parser = self.lake(config, tmp_path)
        (tmp_path / "Lake" / "barclays.csv").unlink()  # an unmounted share looks like this
        with pytest.raises(FileNotFoundError, match="no statement file"):
            master_transform.Loader(parser, include_market=False, strict=True).load_all()
        assert master_transform.Loader(parser, include_market=False).load_all() is None
