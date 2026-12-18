"""Tests for bkanalysis.file_io.write_csv_atomic: complete or not at all, permissions kept, symlinks followed."""

import os
import stat

import pandas as pd
import pytest

from bkanalysis import file_io
from bkanalysis.file_io import TMP_MARKER, write_csv_atomic

DF = pd.DataFrame({"Date": ["2026-01-02", "2026-01-03"], "Amount": [1.5, -2.0], "Memo": ["CAFÉ", "SHOP, INC"]})


def leftovers(folder):
    """Temporary files left behind in `folder` (hidden .<random>.tmp.<name>)."""
    return [p.name for p in folder.iterdir() if TMP_MARKER in p.name]


def test_writes_same_content_as_to_csv(tmp_path):
    target = tmp_path / "out.csv"
    write_csv_atomic(DF, target, index=False)
    expected = tmp_path / "expected.csv"
    DF.to_csv(expected, index=False)
    assert target.read_bytes() == expected.read_bytes()
    assert leftovers(tmp_path) == []


def test_accepts_a_series_and_str_path(tmp_path):
    target = tmp_path / "map.csv"
    write_csv_atomic(pd.Series({"A": "x", "B": "y"}, name="AssetMap"), str(target))
    assert pd.read_csv(target, index_col=0)["AssetMap"].to_dict() == {"A": "x", "B": "y"}


def test_replaces_an_existing_file(tmp_path):
    target = tmp_path / "out.csv"
    target.write_text("old content\n")
    write_csv_atomic(DF, target, index=False)
    assert pd.read_csv(target).equals(DF)
    assert leftovers(tmp_path) == []


def test_failure_keeps_the_old_file_and_removes_the_temporary_one(tmp_path):
    target = tmp_path / "out.csv"
    target.write_text("old content\n")

    class Broken:
        def to_csv(self, path, **kwargs):
            open(path, "w").write("half written")
            raise RuntimeError("disk full")

    with pytest.raises(RuntimeError, match="disk full"):
        write_csv_atomic(Broken(), target)
    assert target.read_text() == "old content\n"
    assert leftovers(tmp_path) == []


def test_failure_without_an_existing_file_creates_nothing(tmp_path):
    class Broken:
        def to_csv(self, path, **kwargs):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        write_csv_atomic(Broken(), tmp_path / "out.csv")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_keeps_the_permissions_of_the_replaced_file(tmp_path):
    target = tmp_path / "out.csv"
    target.write_text("old\n")
    os.chmod(target, 0o664)
    write_csv_atomic(DF, target, index=False)
    assert stat.S_IMODE(target.stat().st_mode) == 0o664


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_new_file_gets_the_usual_permissions_not_owner_only(tmp_path):
    old_umask = os.umask(0o022)
    try:
        target = tmp_path / "out.csv"
        write_csv_atomic(DF, target, index=False)
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_follows_a_symlink_and_replaces_its_target(tmp_path):
    real = tmp_path / "real.csv"
    real.write_text("old\n")
    link = tmp_path / "link.csv"
    link.symlink_to(real)
    write_csv_atomic(DF, link, index=False)
    assert link.is_symlink()
    assert pd.read_csv(real).equals(DF)


def test_relative_path_in_the_current_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_csv_atomic(DF, "out.csv", index=False)
    assert pd.read_csv(tmp_path / "out.csv").equals(DF)
    assert leftovers(tmp_path) == []


def test_missing_folder_raises_like_to_csv_and_writes_nothing(tmp_path):
    with pytest.raises(OSError, match="non-existent directory"):
        write_csv_atomic(DF, tmp_path / "missing" / "out.csv")
    assert list(tmp_path.iterdir()) == []


def test_compression_is_inferred_from_the_target_name(tmp_path):
    target = tmp_path / "out.csv.gz"
    write_csv_atomic(DF, target, index=False)
    assert target.read_bytes()[:2] == b"\x1f\x8b"  # gzip
    assert pd.read_csv(target).equals(DF)
    assert leftovers(tmp_path) == []


def test_explicit_compression_is_passed_through(tmp_path):
    target = tmp_path / "out.csv"
    write_csv_atomic(DF, target, index=False, compression="gzip")
    assert pd.read_csv(target, compression="gzip").equals(DF)


@pytest.mark.skipif(not hasattr(os, "chown"), reason="POSIX ownership")
def test_keeps_the_group_of_the_replaced_file(tmp_path, monkeypatch):
    target = tmp_path / "out.csv"
    target.write_text("old\n")
    real_stat = file_io.Path.stat
    calls = []

    def fake_stat(self, *args, **kwargs):
        st = real_stat(self, *args, **kwargs)
        if self == target:  # pretend the target belongs to another group
            return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid, st.st_gid + 1,
                                   st.st_size, int(st.st_atime), int(st.st_mtime), int(st.st_ctime)))
        return st

    monkeypatch.setattr(file_io.Path, "stat", fake_stat)
    monkeypatch.setattr(file_io.os, "chown", lambda path, uid, gid: calls.append((uid, gid)))
    write_csv_atomic(DF, target, index=False)
    assert calls == [(-1, real_stat(target).st_gid + 1)]


@pytest.mark.skipif(not hasattr(os, "chown"), reason="POSIX ownership")
def test_a_group_the_writer_cannot_set_is_left_as_is(tmp_path, monkeypatch):
    target = tmp_path / "out.csv"
    target.write_text("old\n")
    real_stat = file_io.Path.stat

    def fake_stat(self, *args, **kwargs):
        st = real_stat(self, *args, **kwargs)
        if self == target:
            return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid, st.st_gid + 1,
                                   st.st_size, int(st.st_atime), int(st.st_mtime), int(st.st_ctime)))
        return st

    def refuse(*args):
        raise PermissionError("not a member of that group")

    monkeypatch.setattr(file_io.Path, "stat", fake_stat)
    monkeypatch.setattr(file_io.os, "chown", refuse)
    write_csv_atomic(DF, target, index=False)
    assert pd.read_csv(target).equals(DF)


class _ModeSpy:
    """Writes DF, recording the permissions of the file pandas writes into at that moment."""

    def __init__(self):
        self.modes = []

    def to_csv(self, path, **kwargs):
        if os.path.exists(path):
            self.modes.append(stat.S_IMODE(os.stat(path).st_mode))
        else:
            self.modes.append(None)  # pandas creates it
        DF.to_csv(path, **kwargs)


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
@pytest.mark.parametrize("mode", [0o600, 0o640, 0o664])
def test_replacement_is_owner_only_while_being_written(tmp_path, mode):
    """Replacing a file others can't read never exposes the data, even while the new file is being written."""
    old_umask = os.umask(0o022)
    try:
        target = tmp_path / "out.csv"
        target.write_text("old\n")
        os.chmod(target, mode)
        spy = _ModeSpy()
        write_csv_atomic(spy, target, index=False)
    finally:
        os.umask(old_umask)
    assert spy.modes == [0o600]
    assert stat.S_IMODE(target.stat().st_mode) == mode
    assert pd.read_csv(target).equals(DF)


def test_new_target_is_written_by_pandas_as_usual(tmp_path):
    spy = _ModeSpy()
    write_csv_atomic(spy, tmp_path / "out.csv", index=False)
    assert spy.modes == [None]
