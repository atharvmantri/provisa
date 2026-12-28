# Copyright (c) 2026 Kenneth Stott
# Canary: 3b1f6d2a-9c47-4e08-a5d3-7f20c8e4b961
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""No test leaves the next one a warning of the audit log (REQ-2410; tests/conftest.py
``_audit_writer_settled_between_tests``): neither a record its own store never took, which a stopped
writer keeps in the data folder and the writer after it reports in every later health report, nor a
process's writer that looked at that folder while the test had made it unusable."""

# Requirements: REQ-2410

from __future__ import annotations

import pytest

from provisa.audit import gap_files, writer

pytest_plugins = ("pytester",)

_CONFTEST = "from tests.conftest import _audit_writer_settled_between_tests  # noqa: F401\n"

_TESTS = """
import time

from provisa.audit import gap_files, writer
from provisa.audit.alerts import audit_warnings
from tests.unit.test_audit_store_isolation import _denied, _Org


def test_leaves_records_no_store_takes():
    org = _Org("left_behind")  # no database: no insert into it succeeds
    writer.audit_writer().enqueue(org.record(1))
    writer.audit_writer().enqueue(_denied(org, 2))


def test_the_next_one(monkeypatch):
    async def still_there(_schema, _left):
        return False  # as an application whose control plane still has the org answers

    assert not list(gap_files.folder().glob("*")), "records of the test before are kept"
    looks = writer.AuditWriter(
        gap_files=gap_files.GapFiles(gap_files.folder(), lambda _schema: None, still_there),
        look_s=0.02,
    ).start()
    monkeypatch.setattr(writer, "_writer", looks)
    time.sleep(0.3)
    warned = audit_warnings()
    monkeypatch.undo()
    looks.close(0.1)
    assert warned == []
"""


def test_a_record_no_store_took_is_not_left_to_the_next_test(pytester: pytest.Pytester):
    pytester.makeconftest(_CONFTEST)
    pytester.makepyfile(test_left=_TESTS)

    result = pytester.runpytest_inprocess("-p", "no:cacheprovider", "-p", "no:xdist")

    result.assert_outcomes(passed=2)
    assert writer.audit_writer().pending() == 0
    assert not list(gap_files.folder().glob("*"))


_UNUSABLE = """
import os

from provisa.audit import writer
from provisa.audit.alerts import audit_warnings
from tests.unit.test_audit_failure_level import _until


def test_the_processs_writer_looks_at_a_full_disk(monkeypatch):
    def full(_fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", full)
    writer.shutdown_audit_writer(0.0)
    writer.start_audit_writer()  # it looks as it starts
    _until(lambda: writer.kept_error() is not None)


def test_the_next_one():
    assert audit_warnings() == []
"""


def test_a_folder_a_test_made_unusable_is_not_reported_in_the_next_test(pytester: pytest.Pytester):
    pytester.makeconftest(_CONFTEST)
    pytester.makepyfile(test_unusable=_UNUSABLE)

    result = pytester.runpytest_inprocess("-p", "no:cacheprovider", "-p", "no:xdist")

    result.assert_outcomes(passed=2)
