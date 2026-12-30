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
import json
import os
import re
from types import SimpleNamespace

import fsspec
import pytest
from fsspec.implementations.memory import MemoryFileSystem

from provisa.file_source.files_glob import (
    FileOutsideSourceGlob,
    FilePatternOutsideSource,
    inside_pattern,
    matched_files,
    pattern_base,
    require_inside,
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
        "${n-n:..}/beside/*.csv",
        "${HOME}/*.csv",
        "sub/${n-n:/data}*.csv",
        "%24%7Bn-n:..%7D/beside/*.csv",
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
        _validate_file_globs(SimpleNamespace(sources=[source], tables=[table]), {})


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


# --- a source registered before the config that adds a table to it --------------------------------


def _load(monkeypatch, stored: dict[str, dict], pattern: str) -> None:
    from provisa.core import config_loader
    from provisa.core.models import Table

    async def _get_many(_conn, ids):
        return {i: stored[i] for i in ids if i in stored}

    monkeypatch.setattr("provisa.core.repositories.source.get_many", _get_many)
    table = Table(
        source_id="drop", domain_id="d", schema_name="drop", table_name="t",
        columns=[], file_glob=pattern,
    )  # fmt: skip
    config = SimpleNamespace(sources=[], tables=[table])
    found = asyncio.run(config_loader._stored_glob_sources(None, config))
    config_loader._validate_file_globs(config, found)


@pytest.mark.parametrize("pattern", ["../beside/*.csv", "${n-n:..}/beside/*.csv"])
def test_the_config_load_checks_a_pattern_against_its_stored_source(folder, monkeypatch, pattern):
    stored = {"drop": {"id": "drop", "type": "files", "path": str(folder), "mapping": {}}}
    _load(monkeypatch, stored, "*.csv")
    with pytest.raises(FilePatternOutsideSource):
        _load(monkeypatch, stored, pattern)


def test_the_config_load_holds_a_pattern_to_its_stored_sources_glob(folder, monkeypatch):
    (folder / "secret.csv").write_text(_ROWS)
    row = {"id": "drop", "type": "files", "path": f"{folder}/a*.csv", "mapping": {}}
    for pattern in ("*.csv", "[^a]*.csv"):
        with pytest.raises(FileOutsideSourceGlob, match="secret.csv"):
            _load(monkeypatch, {"drop": row}, pattern)


def test_the_config_load_refuses_a_pattern_of_no_source_or_of_another_kind(monkeypatch):
    with pytest.raises(ValueError, match="neither declared"):
        _load(monkeypatch, {}, "*.csv")
    with pytest.raises(ValueError, match="only for a files source"):
        _load(monkeypatch, {"drop": {"id": "drop", "type": "postgresql", "path": None}}, "*.csv")


# --- a source whose path is a glob ----------------------------------------------------------------


def test_a_pattern_the_adapter_reads_another_way_is_held_to_the_sources_glob(folder):
    """``[^1]`` is ``^`` or 1 to :mod:`glob`, and any character but 1 to the adapter."""
    for name in ("pub1.csv", "pub2.csv"):
        (folder / name).write_text(_ROWS)
    source = f"{folder}/*1.csv"
    assert matched_files(source, "pub[1]*.csv") == [str(folder / "pub1.csv")]
    for read in (matched_files, require_inside):
        with pytest.raises(FileOutsideSourceGlob, match="pub2.csv"):
            read(source, "pub[^1]*.csv")


# --- a source of one file -------------------------------------------------------------------------


@pytest.fixture
def lone(tmp_path):
    """public.csv, the one file of its source, with private.csv beside it."""
    at = tmp_path / "shared"
    at.mkdir()
    (at / "public.csv").write_text(_ROWS)
    (at / "private.csv").write_text("name,salary\nann,1\n")
    return at / "public.csv"


@pytest.mark.parametrize("scheme", ["", "file://"])
def test_a_source_of_one_file_has_that_file_alone(lone, scheme):
    source = f"{scheme}{lone}"
    for pattern in ("*.csv", "p*.csv", "**/*", "./public.csv", "p[u]blic.csv"):
        assert matched_files(source, pattern) == [source]
        require_inside(source, pattern)
    for pattern in ("pr*.csv", "private.csv", "absent.csv", "sub/*.csv"):
        assert matched_files(source, pattern) == []
        with pytest.raises(FilePatternOutsideSource):
            require_inside(source, pattern)


def test_a_remote_source_of_one_file_has_that_file_alone(bucket):
    MemoryFileSystem().pipe("/bkt/drop/z.csv", _ROWS.encode())
    assert matched_files(f"{bucket}/a.csv", "*.csv") == [f"{bucket}/a.csv"]
    assert matched_files(f"{bucket}/a.csv", "z.csv") == []


def test_the_preview_of_a_source_of_one_file_lists_that_file_only(lone):
    from provisa.api.admin._file_glob import file_glob_preview

    for glob in ("*.csv", "**/*"):
        out = file_glob_preview(str(lone), glob, None)
        assert [f["file"] for f in out["files"]] == ["public.csv"]
        assert out["shared_columns"] == ["id", "amount"]
    assert file_glob_preview(str(lone), "pr*.csv", None)["files"] == []
    assert file_glob_preview(str(lone), None, ["private"])["unmatched_tables"] == ["private"]


def _adapter_reads(url: str) -> list[str]:
    """The names the file adapter reads for a pattern's url (GlobParquetTable.findMatchingFiles)."""
    directory, _, name = url.rpartition("/")
    written = name.replace(".", r"\.").replace("*", ".*").replace("?", ".")
    return sorted(n for n in os.listdir(directory) if re.fullmatch(written, n))


@pytest.mark.parametrize("name", ["public.csv", "a(1)+b.csv", "$x{2}|.csv", "noextension"])
def test_the_file_adapter_is_given_the_one_file_of_the_source(tmp_path, name):
    from provisa.federation.pgwire_replica import _files_operand

    for beside in (
        name,
        "private.csv",
        "publicxcsv",
        "a1b.csv",
        "a11b.csv",
        "xx.csv",
        "zoextension",
    ):
        (tmp_path / beside).write_text(_ROWS)
    source = _source(tmp_path / name, "*")
    source.file_glob_tables.append(
        {"name": "beside", "file_glob": "private.csv", "source_file_column": None}
    )
    (table,) = _files_operand(source)["tables"]
    assert "[" in table["url"]  # a pattern, which is what the adapter merges and names files for
    assert _adapter_reads(table["url"]) == [name]
    (named,) = _files_operand(_source(tmp_path / name, name))["tables"]
    assert named["url"] == str((tmp_path / name).resolve())


def test_a_name_the_adapter_cannot_be_given_as_itself_is_not_served(lone):
    """Reached through a link: a source's own path with such a name is a glob."""
    from provisa.federation.pgwire_replica import _files_operand

    odd = lone.parent / "p[ru]*.csv"
    odd.write_text(_ROWS)
    named = lone.parent.parent / "named.csv"
    named.symlink_to(odd)
    for pattern in ("*.csv", "named.csv"):
        assert "tables" not in _files_operand(_source(named, pattern))


# --- a source whose own path is a link ------------------------------------------------------------


def test_a_sources_own_path_may_be_a_link_and_holds_its_patterns_to_where_it_leads(folder):
    """Whoever registers the source chooses its path, so the path may be a link. It is followed
    once: what the adapter is given holds no link of it, and a link inside is still refused."""
    from provisa.federation.pgwire_replica import _files_operand

    one = folder.parent / "one.csv"
    one.symlink_to(folder.parent / "beside" / "c.csv")
    (folder.parent / "beside" / "d.csv").write_text(_ROWS)
    assert matched_files(str(one), "*.csv") == [str(one)]
    (table,) = _files_operand(_source(one, "*.csv"))["tables"]
    assert table["url"] == str((folder.parent / "beside").resolve() / "c[.]csv")

    named = folder.parent / "named"
    named.symlink_to(folder)
    (folder / "lone.csv").symlink_to(folder.parent / "beside" / "c.csv")
    (table,) = _files_operand(_source(named, "a.csv"))["tables"]
    assert table["url"] == str(folder.resolve() / "a.csv")
    with pytest.raises(FilePatternOutsideSource, match="'lone.csv'"):
        matched_files(str(named), "l*.csv")
    with pytest.raises(FilePatternOutsideSource):
        matched_files(str(named), "../one.csv")


def test_a_linked_path_leading_out_of_the_download_roots_is_refused(folder, monkeypatch):
    from provisa.core import source_downloads

    monkeypatch.setattr(source_downloads.settings_registry, "value", lambda _key: [str(folder)])
    (folder / "in.csv").symlink_to(folder / "a.csv")
    (folder / "out.csv").symlink_to(folder.parent / "beside" / "c.csv")
    (folder / "linked").symlink_to(folder.parent / "beside")
    held = source_downloads.checked_mount(str(folder / "in.csv"))
    assert held == (folder / "a.csv").resolve()  # where the link led when it was checked
    for name in ("out.csv", "linked/c.csv"):
        with pytest.raises(source_downloads.DownloadRefused) as refused:
            source_downloads.checked_mount(str(folder / name))
        assert refused.value.code == "files.download_outside_roots"


# --- the text of the model the servers are started with -------------------------------------------


def _as_the_server_reads(text: str, environment: dict[str, str]) -> dict:
    """A model file as Calcite's ModelHandler reads it: references replaced in its text, then
    parsed (EnvironmentVariableSubstitutor, engine-v0.131.1)."""

    def value(found: re.Match[str]) -> str:
        name, default = found.groups()
        return environment[name] if name in environment else default

    return json.loads(re.sub(r"\$\{([^:}]+)(?::([^}]*))?\}", value, text))


def test_no_value_a_user_sets_is_read_as_a_reference_in_the_model(tmp_path):
    from provisa.federation.pgwire_replica import PgwireServer, PortPair, build_model_json
    from provisa.runtime_deps.pgwire_bundles import bundle_spec_for

    typed = "a${SERVER_KEY}b${n-n:/../beside}$1$\\"
    at = tmp_path / typed.replace("/", "").replace("\\", "")
    at.mkdir()
    (at / "a.csv").write_text(_ROWS)
    source = _source(at, "*.csv")
    source.file_glob_tables = [{"name": typed, "file_glob": "*.csv", "source_file_column": typed}]
    source.mapping = {
        "execution_engine": typed,
        "refresh_interval": typed,
        "crawl": {"start_urls": [typed], "user_agent": typed},
        "excel_hints": {"tables": {typed: {"header_rows": 1}}},
    }
    stored = _source(at, "*.csv")
    stored.mapping = {"storage_type": typed, "storage_config": {typed: typed}}
    splunk = SimpleNamespace(
        id="s", type=SimpleNamespace(value="splunk"), base_url=typed, host=None, port=None,
        username=typed, password=typed, database=typed,
        mapping={"use_token": False, "datamodel_filter": typed},
    )  # fmt: skip
    for one in (source, stored, splunk):
        model = build_model_json(one)
        assert typed in json.dumps(model, ensure_ascii=False).replace("\\\\", "\\")
        server = PgwireServer(
            bundle_dir=tmp_path / "server", spec=bundle_spec_for("files"), model=model,
            ports=PortPair(5433, "127.0.0.1", 5533),
        )  # fmt: skip
        text = server.write_model().read_text()
        assert _as_the_server_reads(text, {"SERVER_KEY": "sk"}) == model
        assert "$" not in text
