"""Tests for bkanalysis.clone: a DEV copy of a data root, the source only read, wrong targets refused."""

import json
import locale
import os
import shutil
import stat

import pytest

from bkanalysis import clone as clone_module
from bkanalysis.clone import NOTE, CloneError, clone, main


@pytest.fixture
def source(tmp_path):
    """A small data root, plus things a clone must not take."""
    root = tmp_path / "prod"
    (root / "input" / "statements" / "ubs-pension").mkdir(parents=True)
    (root / "input" / "statements" / "Chase.csv").write_text("a,b\n1,2\n")
    (root / "input" / "statements" / "ubs-pension" / "IVGE.csv").write_text("x\n")
    (root / "input" / "statements" / ".Chase.csv.1234.tmp").write_text("half")
    (root / "input" / "mapping").mkdir()
    (root / "input" / "mapping" / "MemoMapping.csv").write_text("m\n")
    (root / "input" / "mapping" / ".9f3a2b1c4d5e.tmp.MemoMapping.csv").write_text("half")
    (root / "config").mkdir()
    (root / "config" / "config.ini").write_text("[IO]\nfolder_lake = input/statements\n")
    (root / "output").mkdir()
    (root / "output" / "data_manager.csv").write_text("Date\n")
    (root / "Tmp").mkdir()
    (root / "Tmp" / "junk.csv").write_text("junk")
    (root / "notes.txt").write_text("not part of a clone")
    return root


def tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def test_copies_input_config_output_only(source, tmp_path):
    result = clone(source, tmp_path / "dev")
    dev = tmp_path / "dev"
    assert tree(dev) == sorted([
        NOTE, "config/config.ini", "input/mapping/MemoMapping.csv", "input/statements/Chase.csv",
        "input/statements/ubs-pension/IVGE.csv", "output/data_manager.csv"])
    assert (dev / "input" / "statements" / "Chase.csv").read_text() == "a,b\n1,2\n"
    assert result.files == 5 and not result.replaced
    note = json.loads((dev / NOTE).read_text())
    assert note["source"] == str(source.resolve()) and note["folders"] == ["input", "config", "output"]


def test_source_is_untouched(source, tmp_path):
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    clone(source, tmp_path / "dev")
    assert {p: p.read_bytes() for p in source.rglob("*") if p.is_file()} == before


def test_no_partial_folder_left(source, tmp_path):
    clone(source, tmp_path / "dev")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dev", "prod"]


def test_output_is_optional(source, tmp_path):
    for f in (source / "output").iterdir():
        f.unlink()
    (source / "output").rmdir()
    clone(source, tmp_path / "dev")
    assert json.loads((tmp_path / "dev" / NOTE).read_text())["folders"] == ["input", "config"]


def test_keeps_modification_times(source, tmp_path):
    f = source / "input" / "statements" / "Chase.csv"
    os.utime(f, (1_600_000_000, 1_600_000_000))
    clone(source, tmp_path / "dev")
    assert (tmp_path / "dev" / "input" / "statements" / "Chase.csv").stat().st_mtime == 1_600_000_000


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_read_only_source_gives_a_writable_clone(source, tmp_path):
    f = source / "input" / "mapping" / "MemoMapping.csv"
    os.chmod(f, 0o444)
    clone(source, tmp_path / "dev")
    assert stat.S_IMODE((tmp_path / "dev" / "input" / "mapping" / "MemoMapping.csv").stat().st_mode) & stat.S_IWUSR


def test_existing_empty_folder_is_fine(source, tmp_path):
    (tmp_path / "dev").mkdir()
    result = clone(source, tmp_path / "dev")
    assert not result.replaced and (tmp_path / "dev" / NOTE).is_file()


def test_not_a_data_root(tmp_path):
    (tmp_path / "src" / "input").mkdir(parents=True)
    with pytest.raises(CloneError, match="no config/"):
        clone(tmp_path / "src", tmp_path / "dev")


@pytest.mark.parametrize("target", ["prod", "prod/input/dev", "."])
def test_overlap_refused(source, tmp_path, target):
    with pytest.raises(CloneError, match="overlap"):
        clone(source, tmp_path / target)


def test_missing_parent_refused(source, tmp_path):
    with pytest.raises(CloneError, match="doesn't exist"):
        clone(source, tmp_path / "nope" / "dev")


def test_non_empty_target_refused_without_replace(source, tmp_path):
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev" / "mine.txt").write_text("keep")
    with pytest.raises(CloneError, match="--replace"):
        clone(source, tmp_path / "dev")
    assert (tmp_path / "dev" / "mine.txt").read_text() == "keep"


def test_replace_refuses_a_folder_that_is_not_a_clone(source, tmp_path):
    (tmp_path / "dev").mkdir()
    (tmp_path / "dev" / "mine.txt").write_text("keep")
    with pytest.raises(CloneError, match="isn't a clone"):
        clone(source, tmp_path / "dev", replace=True)
    assert (tmp_path / "dev" / "mine.txt").read_text() == "keep"


def test_replace_an_earlier_clone(source, tmp_path):
    clone(source, tmp_path / "dev")
    (tmp_path / "dev" / "output" / "scratch.csv").write_text("dev work")
    (source / "input" / "statements" / "New.csv").write_text("n\n")
    result = clone(source, tmp_path / "dev", replace=True)
    assert result.replaced
    assert (tmp_path / "dev" / "input" / "statements" / "New.csv").is_file()
    assert not (tmp_path / "dev" / "output" / "scratch.csv").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dev", "prod"]


def test_failure_leaves_the_target_untouched(source, tmp_path, monkeypatch):
    clone(source, tmp_path / "dev")
    (tmp_path / "dev" / "output" / "scratch.csv").write_text("dev work")

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(clone_module.shutil, "copyfile", broken)
    with pytest.raises(OSError, match="disk full"):
        clone(source, tmp_path / "dev", replace=True)
    assert (tmp_path / "dev" / "output" / "scratch.csv").read_text() == "dev work"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dev", "prod"]


def test_command_line(source, tmp_path, capsys):
    assert main([str(source), str(tmp_path / "dev")]) == 0
    assert "created" in capsys.readouterr().out
    assert main([str(source), str(tmp_path / "dev")]) == 1
    assert "--replace" in capsys.readouterr().err
    assert main([str(source), str(tmp_path / "dev"), "--replace"]) == 0
    assert "replaced" in capsys.readouterr().out


def _during_copy(monkeypatch, action):
    """Run `action` once, while the clone is copying (after the first check, before publishing)."""
    real = clone_module._copy_tree
    done = []

    def copy_and_act(*args):
        result = real(*args)
        if not done:
            done.append(True)
            action()
        return result

    monkeypatch.setattr(clone_module, "_copy_tree", copy_and_act)


def test_target_filled_during_the_copy_is_left_alone(source, tmp_path, monkeypatch):
    dev = tmp_path / "dev"
    dev.mkdir()

    def fill():
        (dev / "theirs.txt").write_text("keep")

    _during_copy(monkeypatch, fill)
    with pytest.raises(CloneError, match="isn't empty"):
        clone(source, dev)
    assert sorted(p.name for p in dev.iterdir()) == ["theirs.txt"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dev", "prod"]


def test_replace_refused_if_the_target_stops_being_a_clone_during_the_copy(source, tmp_path, monkeypatch):
    dev = tmp_path / "dev"
    clone(source, dev)
    (dev / "output" / "work.csv").write_text("keep")
    _during_copy(monkeypatch, lambda: (dev / NOTE).unlink())
    with pytest.raises(CloneError, match="isn't a clone"):
        clone(source, dev, replace=True)
    assert (dev / "output" / "work.csv").read_text() == "keep"


def test_failed_replacement_puts_the_earlier_clone_back(source, tmp_path, monkeypatch):
    dev = tmp_path / "dev"
    clone(source, dev)
    (dev / "output" / "work.csv").write_text("keep")
    real_rename = clone_module.Path.rename

    def rename(self, target):
        if ".partial-" in self.name:  # publishing the new copy
            raise OSError("rename failed")
        return real_rename(self, target)

    monkeypatch.setattr(clone_module.Path, "rename", rename)
    with pytest.raises(OSError, match="rename failed"):
        clone(source, dev, replace=True)
    assert (dev / "output" / "work.csv").read_text() == "keep"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dev", "prod"]


def _after_final_check(monkeypatch, action):
    """Run `action` right after the check inside _publish passes (the last moment before publishing)."""
    real = clone_module._check
    calls = []

    def check_then_act(*args):
        real(*args)
        calls.append(True)
        if len(calls) == 2:  # the first call is before copying, the second in _publish
            action()

    monkeypatch.setattr(clone_module, "_check", check_then_act)


def test_target_filled_after_the_final_check_is_not_deleted(source, tmp_path, monkeypatch):
    dev = tmp_path / "dev"
    dev.mkdir()
    _after_final_check(monkeypatch, lambda: (dev / "theirs.txt").write_text("keep"))
    with pytest.raises(CloneError, match="isn't empty"):
        clone(source, dev)
    assert (dev / "theirs.txt").read_text() == "keep"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dev", "prod"]


def test_replace_checks_the_folder_it_actually_moved(source, tmp_path, monkeypatch):
    """A clone swapped for a non-clone after the final check is moved back untouched, not deleted."""
    dev = tmp_path / "dev"
    clone(source, dev)

    def swap():
        shutil.rmtree(dev)
        dev.mkdir()
        (dev / "theirs.txt").write_text("keep")

    _after_final_check(monkeypatch, swap)
    with pytest.raises(CloneError, match="isn't a clone"):
        clone(source, dev, replace=True)
    assert sorted(p.name for p in dev.iterdir()) == ["theirs.txt"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dev", "prod"]


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_link_inside_the_source_is_followed(source, tmp_path):
    (source / "input" / "statements" / "alias.csv").symlink_to(source / "input" / "statements" / "Chase.csv")
    clone(source, tmp_path / "dev")
    copied = tmp_path / "dev" / "input" / "statements" / "alias.csv"
    assert not copied.is_symlink() and copied.read_text() == "a,b\n1,2\n"


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_link_outside_the_source_is_refused(source, tmp_path):
    secret = tmp_path / "elsewhere.txt"
    secret.write_text("not for DEV")
    (source / "input" / "statements" / "x.csv").symlink_to(secret)
    with pytest.raises(CloneError, match="outside the source"):
        clone(source, tmp_path / "dev")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["elsewhere.txt", "prod"]


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_link_to_the_target_is_refused_and_the_source_unchanged(source, tmp_path):
    """A link inside the source pointing at the clone being replaced can't make the replacement alter the source."""
    dev = tmp_path / "dev"
    clone(source, dev)
    (source / "input" / "linked").symlink_to(dev / "input")
    before = sorted(str(p) for p in source.rglob("*"))
    with pytest.raises(CloneError, match="outside the source"):
        clone(source, dev, replace=True)
    assert sorted(str(p) for p in source.rglob("*")) == before
    assert (dev / NOTE).is_file()


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_folder_link_loop_is_refused(source, tmp_path):
    (source / "input" / "a").symlink_to(source / "input")
    with pytest.raises(CloneError, match="links back"):
        clone(source, tmp_path / "dev")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["prod"]


def test_leftovers_of_an_interrupted_run_are_reported_not_touched(source, tmp_path):
    old = tmp_path / ".dev.old-1a2b3c4d"
    old.mkdir()
    (old / "data.csv").write_text("only copy")
    result = clone(source, tmp_path / "dev")
    assert any(str(old) in w for w in result.warnings)
    assert (old / "data.csv").read_text() == "only copy"


def test_a_failed_delete_of_the_earlier_clone_is_reported(source, tmp_path, monkeypatch, capsys):
    clone(source, tmp_path / "dev")
    real_rmtree = clone_module.shutil.rmtree

    def keep_old(path, *args, **kwargs):
        if ".old-" not in os.path.basename(path):
            real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(clone_module.shutil, "rmtree", keep_old)
    assert main([str(source), str(tmp_path / "dev"), "--replace"]) == 0
    err = capsys.readouterr().err
    assert "could not be fully deleted" in err and ".dev.old-" in err


def test_config_paths_reaching_outside_the_clone_are_reported(source, tmp_path):
    (source / "config" / "config.ini").write_text(
        "[IO]\nfolder_lake = input/statements\npath_aggregated = ../shared/agg.csv\n"
        "[Mapping]\npath_map = /mnt/prod/input/mapping/MemoMapping.csv\n"
        "[Market]\nsource_map = {'IVGE': ('FILE', r'/mnt/prod/ivge.csv'), 'X': ('FILE', 'input/x.csv')}\n")
    (warning,) = clone(source, tmp_path / "dev").warnings
    assert "path_aggregated: ../shared/agg.csv" in warning
    assert "path_map: /mnt/prod/input/mapping/MemoMapping.csv" in warning
    assert "source_map: /mnt/prod/ivge.csv" in warning
    assert "input/statements" not in warning and "input/x.csv" not in warning


def test_relative_config_gives_no_warning(source, tmp_path):
    assert clone(source, tmp_path / "dev").warnings == []


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_top_level_folder_linking_outside_the_source_is_refused(source, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "mapping").mkdir(parents=True)
    (elsewhere / "mapping" / "MemoMapping.csv").write_text("not for DEV")
    shutil.rmtree(source / "output")
    (source / "output").symlink_to(elsewhere)
    with pytest.raises(CloneError, match="outside the source"):
        clone(source, tmp_path / "dev")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["elsewhere", "prod"]


def test_lowercase_file_source_is_reported(source, tmp_path):
    (source / "config" / "config.ini").write_text(
        "[Market]\nsource_map = {'IVGE': ('file', '/mnt/prod/ivge.csv'), 'URTH': ('YAHOO',)}\n")
    (warning,) = clone(source, tmp_path / "dev").warnings
    assert "source_map: /mnt/prod/ivge.csv" in warning


def test_unparsable_source_map_is_reported_not_fatal(source, tmp_path):
    (source / "config" / "config.ini").write_text("[Market]\nsource_map = {'IVGE': ('FILE', \n")
    (warning,) = clone(source, tmp_path / "dev").warnings
    assert "couldn't be parsed" in warning
    assert (tmp_path / "dev" / NOTE).is_file()


@pytest.mark.skipif(locale.getpreferredencoding(False).lower().replace("-", "") != "utf8",
                    reason="needs a UTF-8 default encoding to make the cp1252 file undecodable")
def test_config_in_another_encoding_is_reported_not_fatal(source, tmp_path):
    """The check reads config.ini as the pipeline does (default encoding); a decoding failure is a warning."""
    (source / "config" / "config.ini").write_bytes("[IO]\n# cost in \u00a3\nfolder_lake = input\n".encode("cp1252"))
    (warning,) = clone(source, tmp_path / "dev").warnings
    assert "could not be read" in warning
    assert (tmp_path / "dev" / NOTE).is_file()
