# Copyright (c) 2026 Kenneth Stott
# Canary: 2598f401-9302-4d60-b492-bd9c49e39d4b
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A table's file pattern reads only files inside its source's own path (REQ-788): in the preview,
the save, the config load, the freshness probe and the model the file adapter is started with."""

# Requirements: REQ-788

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import fsspec
import pytest
from fsspec.implementations.memory import MemoryFileSystem

from provisa.file_source.files_glob import (
    FilePatternOutsideSource,
    inside_pattern,
    matched_files,
    pattern_base,
    stat_matched_files,
)

_ROWS = "id,amount\n1,10\n"


@pytest.fixture
def folder(tmp_path):
    """A source folder holding a.csv and sub/b.csv, with another folder beside it."""
    source = tmp_path / "drop"
    (source / "sub").mkdir(parents=True)
    (source / "a.csv").write_text(_ROWS)
    (source / "sub" / "b.csv").write_text(_ROWS)
    beside = tmp_path / "beside"
    beside.mkdir()
    (beside / "c.csv").write_text(_ROWS)
    return source


@pytest.mark.parametrize(
    ("written", "resolved"),
    [
        ("*.csv", "*.csv"),
        ("./sub/*.csv", "sub/*.csv"),
        ("sub/../*.csv", "*.csv"),
        ("sub//b.csv", "sub/b.csv"),
        ("**/*.csv", "**/*.csv"),
        ("..data/*.csv", "..data/*.csv"),
        ("[ab]?.csv", "[ab]?.csv"),
        ("100%.csv", "100%.csv"),
        ("a%20b.csv", "a%20b.csv"),
        ("at 10:30.csv", "at 10:30.csv"),
    ],
)
def test_a_pattern_inside_the_source_is_kept_with_its_dots_resolved(written, resolved):
    assert inside_pattern(written) == resolved


@pytest.mark.parametrize(
    "written",
    [
        "/data/*.csv",
        "//share/data/*.csv",
        "../beside/*.csv",
        "..",
        "sub/../../beside/*.csv",
        "*/../../beside/*.csv",
        ".. /beside/*.csv",
        "%2e%2e/beside/*.csv",
        "%252e%252e/beside/*.csv",
        "..%2fbeside/*.csv",
        "%2Fdata/*.csv",
        "..\\beside\\*.csv",
        "sub\\..\\..\\beside\\*.csv",
        "..%5cbeside/*.csv",
        "\\\\share\\data\\*.csv",
        "C:\\data\\*.csv",
        "c:/data/*.csv",
        "./c:/data/*.csv",
        "C:data.csv",
        "c%3A/data/*.csv",
        "file:///data/*.csv",
        "s3://other/*.csv",
        "x::file:/data/*.csv",
    ],
)
def test_a_pattern_naming_a_place_outside_the_source_is_refused_by_name(folder, written):
    with pytest.raises(FilePatternOutsideSource) as refused:
        inside_pattern(written)
    assert refused.value.params == {"glob": written}
    assert repr(written) in str(refused.value)
    with pytest.raises(FilePatternOutsideSource):
        matched_files(str(folder), written)


def test_the_answer_does_not_depend_on_what_is_outside(folder):
    messages = set()
    for name in ("c.csv", "absent.csv"):
        with pytest.raises(FilePatternOutsideSource) as refused:
            matched_files(str(folder), f"../beside/{name}")
        messages.add(str(refused.value).replace(name, ""))
    assert len(messages) == 1


@pytest.mark.parametrize("scheme", ["", "file://"])
@pytest.mark.parametrize(
    ("pattern", "link"),
    [
        ("linked/*.csv", "linked"),
        ("linked/*.none", "linked"),
        ("lone.csv", "lone.csv"),
        ("l*.csv", "lone.csv"),
        ("*.txt", ".dotted.txt"),  # the adapter's * takes a leading dot
        ("*/c.csv", "linked/c.csv"),
        # The adapter matches names with a regular expression, so these may be any name it
        # lists, and any ** walks the tree.
        ("[^z]*.csv", ".dotted.txt"),
        ("(a|lone).csv", ".dotted.txt"),
        ("d**.txt", "sub/deep.txt"),
        ("linked\\*.csv", ".dotted.txt"),
    ],
)
def test_a_link_that_leads_out_of_the_source_is_refused_by_its_name(folder, scheme, pattern, link):
    (folder / "linked").symlink_to(folder.parent / "beside")
    (folder / "lone.csv").symlink_to(folder.parent / "beside" / "c.csv")
    (folder / ".dotted.txt").symlink_to(folder.parent / "beside" / "c.csv")
    (folder / "sub" / "deep.txt").symlink_to(folder.parent / "beside" / "c.csv")
    with pytest.raises(FilePatternOutsideSource) as refused:
        matched_files(f"{scheme}{folder}", pattern)
    assert repr(link) in str(refused.value)
    assert "beside" not in str(refused.value)  # where the link leads is not said


def test_a_link_inside_the_source_is_followed(folder, tmp_path):
    """A mounted volume's files are links into a folder of the same volume."""
    (folder / "now.csv").symlink_to(folder / "sub" / "b.csv")
    assert matched_files(str(folder), "now.csv") == [str(folder / "now.csv")]
    # The source's own folder may be a link: its path says where its files are.
    named = tmp_path / "named"
    named.symlink_to(folder)
    assert matched_files(str(named), "sub/*.csv") == [str(named / "sub" / "b.csv")]


def test_the_directory_of_a_pattern_is_the_sources_own(folder):
    assert pattern_base(str(folder)) == str(folder)
    assert pattern_base(str(folder / "a.csv")) == str(folder)
    assert pattern_base(str(folder / "*.csv")) == str(folder)
    # A path that is not there holds no files, and the directory above it is not read for it.
    assert matched_files(str(folder / "gone"), "*.csv") == []
    with pytest.raises(ValueError, match="names no path"):
        matched_files("", "*.csv")


@pytest.fixture
def bucket():
    fs = MemoryFileSystem()
    for name in ("/bkt/drop/a.csv", "/bkt/drop/sub/b.csv", "/bkt/beside/c.csv", "/bkt/d.csv"):
        fs.pipe(name, _ROWS.encode())
    yield "memory://bkt/drop"
    fs.rm("/bkt", recursive=True)


@pytest.mark.parametrize("end", ["", "/", "/a.csv", "/*.csv"])
def test_a_remote_pattern_is_evaluated_in_the_sources_folder(bucket, end):
    assert [f.rsplit("/", 1)[-1] for f in matched_files(bucket + end, "*.csv")] == ["a.csv"]
    with pytest.raises(FilePatternOutsideSource):
        matched_files(bucket + end, "../beside/*.csv")


class _Linking(MemoryFileSystem):
    """A remote folder that lists ``linked`` as the symbolic link it is, and follows it."""

    protocol = "sftp"
    cachable = False

    @classmethod
    def _strip_protocol(cls, path):
        return MemoryFileSystem._strip_protocol(path.replace("sftp://", "memory://"))

    def ls(self, path, detail=True, **kwargs):
        listed = super().ls(path, detail=True, **kwargs)
        listed = [{**e, "type": "link"} if e["name"].endswith("/linked") else e for e in listed]
        return listed if detail else [e["name"] for e in listed]


def test_a_remote_link_is_refused_by_its_name(bucket, monkeypatch):
    fs = _Linking()
    fs.pipe("/bkt/drop/linked/e.csv", _ROWS.encode())
    monkeypatch.setattr(fsspec.core, "url_to_fs", lambda url, **_: (fs, fs._strip_protocol(url)))
    assert matched_files("sftp://bkt/drop", "sub/*.csv") == ["sftp:///bkt/drop/sub/b.csv"]
    with pytest.raises(FilePatternOutsideSource, match="'linked'"):
        matched_files("sftp://bkt/drop", "linked/*.csv")


# --- every place a pattern is read ----------------------------------------------------------------


def _source(folder, pattern: str) -> SimpleNamespace:
    return SimpleNamespace(
        id="drop",
        type=SimpleNamespace(value="files"),
        path=str(folder),
        mapping={},
        file_glob_tables=[{"name": "t", "file_glob": pattern, "source_file_column": None}],
    )


@pytest.mark.parametrize("pattern", ["../beside/*.csv", "/data/*.csv", "linked/*.csv"])
def test_the_file_adapter_is_given_no_pattern_outside_the_source(folder, pattern, caplog):
    """The source's other tables are served, and a read of this one is refused by name."""
    from provisa.federation import served_tables
    from provisa.federation.pgwire_replica import _files_operand, ensure_endpoint

    (folder / "linked").symlink_to(folder.parent / "beside")
    source = _source(folder, pattern)
    own = {"name": "own", "file_glob": "a.csv", "source_file_column": None}
    source.file_glob_tables.append(own)
    assert [t["name"] for t in _files_operand(source)["tables"]] == ["own"]
    assert repr(pattern) in caplog.text
    served_tables.serve_glob_tables("drop", source.file_glob_tables)
    try:
        source.table_name = "t"
        with pytest.raises(FilePatternOutsideSource):
            ensure_endpoint(source)
    finally:
        served_tables.serve_glob_tables("drop", [])


def test_a_refused_pattern_leaves_a_statement_of_other_tables_alone():
    """An engine's attach records it as this table not being queryable."""
    from provisa.federation.native_backend import NativeEngineBackend

    assert issubclass(FilePatternOutsideSource, NativeEngineBackend._attach_errors)


def test_the_file_adapter_is_given_the_resolved_pattern(folder):
    from provisa.federation.pgwire_replica import _files_operand

    (table,) = _files_operand(_source(folder, "sub/../*.csv"))["tables"]
    assert table["url"] == f"{folder.resolve()}/*.csv"


def test_a_drive_table_is_given_no_pattern_outside_the_source():
    from provisa.federation.pgwire_replica import _files_operand

    source = _source("onedrive://ann@example.com/Reports", "../Other/*.csv")
    source.database, source.username, source.password = "tid", "cid", "sec"
    assert "tables" not in _files_operand(source)


def test_the_probe_refuses_rather_than_answering_no_token(folder):
    from provisa.events.probes import glob_token

    with pytest.raises(FilePatternOutsideSource):
        stat_matched_files(str(folder), "../beside/*.csv")
    with pytest.raises(FilePatternOutsideSource):
        asyncio.run(glob_token(str(folder), "../beside/*.csv"))


def test_the_preview_and_the_save_refuse_by_name(folder, monkeypatch):
    from provisa.api.admin._file_glob import file_glob_preview, table_file_glob_refusal

    with pytest.raises(FilePatternOutsideSource):
        file_glob_preview(str(folder), "../beside/*.csv", None)

    async def _get(_conn, sid):
        return {"id": sid, "type": "files", "path": str(folder), "mapping": {}}

    monkeypatch.setattr("provisa.core.repositories.source.get", _get)
    model = SimpleNamespace(table_name="t", source_id="drop", file_glob="../beside/*.csv")
    refused = asyncio.run(table_file_glob_refusal(None, model))
    assert refused is not None and refused.success is False
    assert refused.code == "schema.file_outside_source_glob"
    assert refused.params == {"glob": "../beside/*.csv"}


def test_the_config_load_refuses_by_name(folder):
    from provisa.core.config_loader import _validate_file_globs
    from provisa.core.models import Source, SourceType, Table

    source = Source(id="drop", type=SourceType("files"), path=str(folder))
    table = Table(
        source_id="drop", domain_id="d", schema_name="drop", table_name="t",
        columns=[], file_glob="../beside/*.csv",
    )  # fmt: skip
    with pytest.raises(FilePatternOutsideSource):
        _validate_file_globs(SimpleNamespace(sources=[source], tables=[table]))


def test_a_copy_of_a_pattern_outside_the_source_is_recorded_as_no_copy(folder, monkeypatch):
    """A read served from a replica never starts the source's server, where the pattern is refused."""
    from provisa.api.app_rebuild import _unbuild_outside_source
    from provisa.federation import replica_state

    built = [
        SimpleNamespace(key=("drop", "drop", "out"), exists=True),
        SimpleNamespace(key=("drop", "drop", "out", "eu"), exists=True),
        SimpleNamespace(key=("drop", "drop", "never_built"), exists=False),
        SimpleNamespace(key=("drop", "drop", "own"), exists=True),
        SimpleNamespace(key=("other", "drop", "out"), exists=True),
    ]
    unbuilt: list[tuple] = []

    async def _read_all(_conn):
        return built

    async def _unbuild(_conn, key):
        unbuilt.append(key)
        return True

    class _Acquired:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *_exc):
            return None

    monkeypatch.setattr(replica_state, "read_all", _read_all)
    monkeypatch.setattr(replica_state, "unbuild", _unbuild)
    state = SimpleNamespace(tenant_db=SimpleNamespace(acquire=_Acquired))
    specs = [
        {"name": "out", "file_glob": "../beside/*.csv"},
        {"name": "never_built", "file_glob": "../beside/*.csv"},
        {"name": "own", "file_glob": "*.csv"},
    ]
    asyncio.run(_unbuild_outside_source(state, _source(folder, "*.csv"), specs))
    assert unbuilt == [("drop", "drop", "out"), ("drop", "drop", "out", "eu")]
