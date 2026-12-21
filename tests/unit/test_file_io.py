"""Tests for bkanalysis.file_io.write_csv_atomic (and write_text_atomic, which shares its core): complete or not at
all, permissions kept, symlinks followed."""

import errno
import os
import shutil
import stat
import subprocess
import sys

import pandas as pd
import pytest

from bkanalysis import file_io
from bkanalysis.file_io import TMP_MARKER, ReplacedNotSyncedError, write_csv_atomic, write_text_atomic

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


# --- CodeRabbit review on PR #47 ---------------------------------------------------------------------------------

def test_home_folder_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    write_csv_atomic(DF, "~/out.csv", index=False)
    assert pd.read_csv(tmp_path / "out.csv").equals(DF)


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_compression_comes_from_the_name_asked_for_not_the_link_target(tmp_path):
    real = tmp_path / "backing"
    real.write_text("old\n")
    link = tmp_path / "out.csv.gz"
    link.symlink_to(real)
    write_csv_atomic(DF, link, index=False)
    assert pd.read_csv(link).equals(DF)  # gzip, readable through the .gz name


def test_append_mode_is_refused_and_the_file_left_alone(tmp_path):
    target = tmp_path / "out.csv"
    target.write_text("old\n")
    with pytest.raises(ValueError, match="mode"):
        write_csv_atomic(DF, target, index=False, mode="a")
    assert target.read_text() == "old\n"
    assert leftovers(tmp_path) == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
@pytest.mark.parametrize("exists", [False, True])
def test_works_under_a_umask_that_removes_the_owner_write_permission(tmp_path, exists):
    target = tmp_path / "out.csv"
    if exists:
        target.write_text("old\n")
        os.chmod(target, 0o640)
    old_umask = os.umask(0o377)
    try:
        write_csv_atomic(DF, target, index=False)
    finally:
        os.umask(old_umask)
    assert pd.read_csv(target).equals(DF)
    assert stat.S_IMODE(target.stat().st_mode) == (0o640 if exists else 0o400)


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="POSIX permissions, not as root")
def test_a_file_the_writer_may_not_write_is_not_replaced(tmp_path):
    """Like a plain to_csv: write access to the folder alone doesn't allow replacing a read-only file."""
    target = tmp_path / "out.csv"
    target.write_text("old\n")
    os.chmod(target, 0o444)
    with pytest.raises(PermissionError):
        write_csv_atomic(DF, target, index=False)
    assert target.read_text() == "old\n"
    assert leftovers(tmp_path) == []


def _acl_supported(folder):
    if not hasattr(os, "getxattr") or shutil.which("setfacl") is None:
        return False
    probe = folder / "probe"
    probe.write_text("")
    ok = subprocess.run(["setfacl", "-m", f"u:{os.getuid()}:r", str(probe)], capture_output=True).returncode == 0
    probe.unlink()
    return ok


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux ACLs")
def test_an_inherited_acl_grants_nothing_the_old_file_did_not(tmp_path):
    """A folder default ACL giving another account read access must not reach a file whose old version excluded it."""
    if not _acl_supported(tmp_path):
        pytest.skip("no ACL support here")
    other = 65534  # nobody: an account the old file doesn't grant
    folder = tmp_path / "out"
    folder.mkdir()
    target = folder / "out.csv"
    target.write_text("old\n")
    os.chmod(target, 0o640)
    subprocess.run(["setfacl", "-d", "-m", f"u:{other}:r", str(folder)], check=True)
    write_csv_atomic(DF, target, index=False)
    acl = subprocess.run(["getfacl", "-n", "-p", str(target)], capture_output=True, text=True, check=True).stdout
    assert f"user:{other}:" not in acl
    assert stat.S_IMODE(target.stat().st_mode) == 0o640


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux ACLs")
def test_the_old_file_acl_is_kept(tmp_path):
    if not _acl_supported(tmp_path):
        pytest.skip("no ACL support here")
    other = 65534
    target = tmp_path / "out.csv"
    target.write_text("old\n")
    os.chmod(target, 0o640)
    subprocess.run(["setfacl", "-m", f"u:{other}:r", str(target)], check=True)
    write_csv_atomic(DF, target, index=False)
    acl = subprocess.run(["getfacl", "-n", "-p", str(target)], capture_output=True, text=True, check=True).stdout
    assert f"user:{other}:r--" in acl


def _failing_dir_fsync(err):
    real = os.fsync

    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(err, os.strerror(err))
        real(fd)
    return fsync


@pytest.mark.skipif(os.name != "posix", reason="folder fsync")
def test_folder_sync_not_supported_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "fsync", _failing_dir_fsync(errno.EINVAL))
    write_csv_atomic(DF, tmp_path / "out.csv", index=False)
    assert pd.read_csv(tmp_path / "out.csv").equals(DF)


@pytest.mark.skipif(os.name != "posix", reason="folder fsync")
def test_folder_sync_storage_error_is_raised_saying_the_file_was_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "fsync", _failing_dir_fsync(errno.EIO))
    with pytest.raises(ReplacedNotSyncedError, match="was replaced"):  # an OSError
        write_csv_atomic(DF, tmp_path / "out.csv", index=False)
    assert pd.read_csv(tmp_path / "out.csv").equals(DF)


class TestWriteTextAtomic:
    def test_writes_the_text_exactly(self, tmp_path):
        target = tmp_path / "status.json"
        write_text_atomic('{"a": "é"}\r\n', target)
        assert target.read_bytes() == '{"a": "é"}\r\n'.encode("utf-8")
        assert leftovers(tmp_path) == []

    @pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
    def test_replaces_an_existing_file_keeping_its_permissions(self, tmp_path):
        target = tmp_path / "status.json"
        target.write_text("old")
        os.chmod(target, 0o640)
        write_text_atomic("new", target)
        assert target.read_text() == "new" and stat.S_IMODE(target.stat().st_mode) == 0o640

    def test_failure_keeps_the_old_file_and_removes_the_temporary_one(self, tmp_path, monkeypatch):
        target = tmp_path / "status.json"
        target.write_text("old")

        def broken(tmp):
            raise OSError("disk full")

        monkeypatch.setattr(file_io, "_fsync_file", broken)
        with pytest.raises(OSError, match="disk full"):
            write_text_atomic("new", target)
        assert target.read_text() == "old" and leftovers(tmp_path) == []
