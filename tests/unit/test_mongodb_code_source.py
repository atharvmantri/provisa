# Copyright (c) 2026 Kenneth Stott
# Canary: 9d27b4e1-3c58-4a06-8f91-e5b0c62d7a13
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""REQ-2489: a MongoDB source's built-in code source -- its code written from the source's row and
its registered tables, its credentials held as declared secrets, and each read's filters, columns,
order and limit compiled into a MongoDB find that keeps every document the statement keeps."""

# Requirements: REQ-2489

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from provisa.codesource.bundle import BundleRefused
from provisa.mongodb import code_source as cs


def _row(**given) -> dict:
    row = {"host": "mongo.local", "port": 27017, "username": None, "password_ref": None}
    row.update(given)
    return row


def _table(name: str = "orders", schema: str = "shop", **given) -> dict:
    table = {
        "source_id": "docs",
        "schema_name": schema,
        "table_name": name,
        "query_template": None,
        "columns": [
            {"column_name": "doc_key", "data_type": "varchar", "path": "_id"},
            {"column_name": "order_id", "data_type": "integer", "path": None},
            {"column_name": "status", "data_type": "varchar", "path": None},
            {"column_name": "total", "data_type": "decimal(10,2)", "path": None},
            {"column_name": "placed", "data_type": "timestamp", "path": None},
            {"column_name": "due", "data_type": "date", "path": None},
            {"column_name": "tier", "data_type": "varchar", "path": "customer.tier"},
            {"column_name": "since", "data_type": "integer", "path": "customer.since"},
        ],
    }
    table.update(given)
    return table


def _config() -> dict:
    config, _, _ = cs.configuration("docs", _row(), [_table()])
    return config


def _context(filters=(), order_by=(), limit=None, columns=("order_id",)) -> dict:
    return {
        "filters": list(filters),
        "order_by": list(order_by),
        "limit": limit,
        "columns": list(columns),
    }


def _find(**context) -> dict:
    return cs.compiled_read(_config(), "orders", _context(**context))


# -- the source -----------------------------------------------------------------------------------


def test_a_password_is_held_as_its_declared_secret():
    reached, secrets = cs.connection("docs", "mongo.local", 27017, "reader", "${secret:MONGO_PW}")
    assert reached == {
        "address": "mongo.local",
        "port": 27017,
        "username": "reader",
        "password": {"$secret": "credential"},
    }
    assert secrets == {"credential": "${secret:MONGO_PW}"}


def test_a_password_given_as_a_value_is_refused_by_name():
    with pytest.raises(BundleRefused) as refused:
        cs.connection("docs", "mongo.local", 27017, "reader", "hunter2")
    assert refused.value.code == "codesource.credential_not_reference"
    assert "hunter2" not in str(refused.value)


def test_a_host_and_user_given_as_references_are_declared_never_resolved():
    reached, secrets = cs.connection(
        "docs", "${env:MONGO_HOST:-localhost}", None, "${env:MONGO_USER}", None
    )
    assert reached["address"] == {"$secret": "address"}
    assert reached["username"] == {"$secret": "username"}
    assert reached["password"] is None
    assert secrets == {"address": "${env:MONGO_HOST:-localhost}", "username": "${env:MONGO_USER}"}


def test_a_password_without_a_user_is_not_read():
    """As the native reader's client is made: a password goes with a user."""
    reached, secrets = cs.connection("docs", "mongo.local", 27017, None, "${secret:PW}")
    assert reached["password"] is None
    assert secrets == {}


def test_a_connection_string_is_used_as_given():
    uri = "mongodb+srv://cluster.example.net/?tls=true&replicaSet=rs0"
    reached, _ = cs.connection("docs", uri, None, None, None)
    assert reached["address"] == uri
    assert reached["port"] is None


def test_a_connection_string_with_a_port_is_refused():
    with pytest.raises(BundleRefused) as refused:
        cs.connection("docs", "mongodb://a:27017,b:27017/", 27017, None, None)
    assert refused.value.code == "codesource.mongodb_connection_string_with_port"


def test_a_connection_string_naming_its_own_password_is_refused():
    with pytest.raises(BundleRefused) as refused:
        cs.connection("docs", "mongodb://reader:hunter2@mongo.local/", None, None, None)
    assert refused.value.code == "codesource.credential_not_reference"
    assert "hunter2" not in str(refused.value)


def test_a_source_naming_no_host_is_refused():
    with pytest.raises(BundleRefused) as refused:
        cs.connection("docs", "", None, None, None)
    assert refused.value.code == "codesource.mongodb_host_missing"


# -- the tables -----------------------------------------------------------------------------------


def test_each_collection_table_is_a_function_its_columns_at_their_paths():
    config = _config()
    table = config["tables"]["orders"]
    assert (table["database"], table["collection"]) == ("shop", "orders")
    paths = {c["name"]: c["path"] for c in table["columns"]}
    assert paths["doc_key"] == "_id"
    assert paths["order_id"] == "order_id"  # registered at no path: the field of its name
    assert paths["tier"] == "customer.tier"


def test_a_pipeline_table_stays_the_native_read():
    pipeline = _table("big_orders", query_template='[{"$match": {"total": {"$gt": 100}}}]')
    config, _, _ = cs.configuration("docs", _row(), [_table(), pipeline])
    assert list(config["tables"]) == ["orders"]
    state = SimpleNamespace(tables=[_table(), pipeline])
    assert cs.serves_as_table(state, "docs", "orders")
    assert not cs.serves_as_table(state, "docs", "big_orders")


def test_another_sources_tables_are_not_its_own():
    config, _, _ = cs.configuration("docs", _row(), [_table(), _table(source_id="other")])
    assert list(config["tables"]) == ["orders"]


def test_a_table_name_in_two_databases_is_not_served_and_leaves_the_others():
    tables = [_table(schema="a"), _table(schema="b"), _table("items")]
    config, _, unserved = cs.configuration("docs", _row(), tables)
    assert list(config["tables"]) == ["items"]
    assert list(unserved) == ["orders"]
    assert "more than one database" in unserved["orders"]
    state = SimpleNamespace(tables=tables)
    assert not cs.serves_as_table(state, "docs", "orders")
    assert cs.serves_as_table(state, "docs", "items")


@pytest.mark.parametrize("data_type", ["bytea", "integer[]", "array(varchar)"])
def test_a_table_with_a_column_of_no_live_read_is_not_served_and_leaves_the_others(data_type):
    broken = _table(columns=[{"column_name": "blob", "data_type": data_type, "path": None}])
    config, _, unserved = cs.configuration("docs", _row(), [broken, _table("items")])
    assert list(config["tables"]) == ["items"]
    assert "orders.blob" in unserved["orders"]


def test_a_host_holding_a_reference_inside_it_is_refused_by_name():
    with pytest.raises(BundleRefused) as refused:
        cs.connection("docs", "mongodb://${env:MONGO_HOST}/", None, None, None)
    assert refused.value.code == "codesource.mongodb_host_reference_embedded"


def test_the_code_is_the_same_bytes_from_the_same_row_and_tables(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    cs.write_code(first, _config())
    cs.write_code(second, _config())
    assert (first / cs.CONFIG_FILE).read_bytes() == (second / cs.CONFIG_FILE).read_bytes()
    assert cs.load_config(first) == _config()


def test_the_manifest_declares_each_table_typed_as_registered():
    manifest = cs.MongoCode(_config()).manifest()
    (export,) = manifest.exports
    assert export.name == "orders"
    row = manifest.types[export.returns.name]
    kinds = {f.name: f.shape.ir for f in row.fields}
    assert kinds["order_id"] == "bigint"
    assert kinds["total"] == "numeric"
    assert kinds["placed"] == "timestamp"
    assert kinds["due"] == "date"
    assert kinds["status"] == "text"


def test_the_operations_name_secrets_never_values():
    config, _, _ = cs.configuration(
        "docs", _row(username="reader", password_ref="${secret:PW}"), [_table()]
    )
    ops = cs.operations(config)
    assert ops["type"] == "mongodb"
    assert ops["password"] == {"$secret": "credential"}
    assert "${secret:PW}" not in json.dumps(ops)
    assert ops["tables"]["orders"]["columns"]["tier"] == {
        "path": "customer.tier",
        "decoding": "text",
    }


# -- the reads ------------------------------------------------------------------------------------


def test_a_number_filter_and_the_limit_reach_mongodb():
    find = _find(filters=[{"column": "order_id", "op": "gt", "value": 5}], limit=10)
    assert find["filter"] == {"order_id": {"$gt": {"$numberLong": "5"}}}
    assert find["limit"] == 10
    assert (find["database"], find["collection"]) == ("shop", "orders")


def test_only_the_columns_read_are_projected():
    find = _find(columns=["order_id", "tier"])
    assert find["projection"] == {"customer.tier": 1, "order_id": 1, "_id": 0}


def test_the_id_is_projected_when_read():
    assert _find(columns=["doc_key"])["projection"] == {"_id": 1}


def test_a_count_reads_only_the_id():
    assert _find(columns=[])["projection"] == {"_id": 1}


def test_a_path_beneath_another_read_is_projected_once():
    config = _config()
    config["tables"]["orders"]["columns"].append(
        {"name": "customer", "path": "customer", "type": "json"}
    )
    find = cs.compiled_read(config, "orders", _context(columns=["tier", "customer"]))
    assert find["projection"] == {"customer": 1, "_id": 0}


def test_a_ne_keeps_no_null_or_missing_value():
    find = _find(filters=[{"column": "order_id", "op": "ne", "value": 3}], limit=5)
    assert find["filter"] == {"order_id": {"$nin": [{"$numberLong": "3"}, None]}}
    assert find["limit"] == 5


def test_a_text_comparison_keeps_values_mongodb_does_not_compare_and_sends_no_limit():
    """A text column holding a number, a document or a time is written as text by the worker and
    compared by the engine: the find keeps it, so the limit is the engine's. A null and a missing
    field are kept by no equality."""
    find = _find(filters=[{"column": "status", "op": "eq", "value": "open"}], limit=5)
    assert find["filter"] == {
        "$or": [{"status": {"$in": ["open"]}}, {"status": {"$type": cs._RENDERED}}]
    }
    assert find["limit"] is None
    assert find["sort"] == []


def test_an_object_id_compared_as_its_hex_is_kept():
    """``_id`` read as text is an ObjectId's hex: the find keeps that ObjectId and that string,
    and no other document."""
    hex_id = "64b7f0c2a1b2c3d4e5f60718"
    find = _find(filters=[{"column": "doc_key", "op": "eq", "value": hex_id}])
    assert find["filter"]["$or"][0] == {"_id": {"$in": [hex_id, {"$oid": hex_id}]}}


def test_a_text_naming_a_number_keeps_the_numbers_it_may_be():
    find = _find(filters=[{"column": "status", "op": "in", "value": ["5", "true"]}])
    assert find["filter"]["$or"][0] == {
        "status": {
            "$in": [
                "5",
                {"$numberLong": "5"},
                {"$numberDouble": "5.0"},
                {"$numberDecimal": "5"},
                "true",
                True,
            ]
        }
    }


def test_a_text_ne_keeps_every_document_of_another_value_but_null():
    hex_id = "64b7f0c2a1b2c3d4e5f60718"
    find = _find(filters=[{"column": "doc_key", "op": "ne", "value": hex_id}])
    assert find["filter"] == {
        "$or": [
            {"_id": {"$nin": [hex_id, {"$oid": hex_id}, None]}},
            {"_id": {"$type": "array"}},
        ]
    }


def test_a_pattern_keeps_values_of_every_type_but_null():
    find = _find(filters=[{"column": "status", "op": "like", "value": "op%"}])
    assert find["filter"]["$or"][1] == {"status": {"$type": cs._NOT_STRING}}
    assert "null" not in cs._NOT_STRING
    assert "string" not in cs._NOT_STRING


def test_a_json_column_is_compared_by_the_engine():
    config = _config()
    config["tables"]["orders"]["columns"].append({"name": "doc", "path": "doc", "type": "json"})
    context = _context(filters=[{"column": "doc", "op": "eq", "value": "{}"}], limit=3)
    find = cs.compiled_read(config, "orders", context)
    assert find["filter"] == {}
    assert find["limit"] is None


def test_a_value_of_no_form_of_its_columns_type_is_compared_by_the_engine():
    """``order_id > 2.5`` is a statement on an integer column: MongoDB is sent none of it."""
    find = _find(filters=[{"column": "order_id", "op": "gt", "value": 2.5}], limit=3)
    assert find["filter"] == {}
    assert find["limit"] is None
    text = _find(filters=[{"column": "order_id", "op": "in", "value": [1, "five"]}])
    assert text["filter"] == {}


def test_a_limit_of_zero_is_not_sent():
    """MongoDB reads a limit of 0 as none."""
    find = _find(
        order_by=[{"column": "order_id", "descending": True, "nulls_first": False}], limit=0
    )
    assert find["limit"] is None


def test_a_text_range_is_left_to_the_engine():
    """MongoDB compares strings by their bytes, the engine by its collation."""
    find = _find(filters=[{"column": "status", "op": "gt", "value": "b"}], limit=5)
    assert find["filter"] == {}
    assert find["limit"] is None


def test_like_is_an_anchored_regular_expression():
    assert cs.like_regex("ab%") == "\\Aab.*\\z"
    assert cs.like_regex("a_c") == "\\Aa.c\\z"
    assert cs.like_regex("50\\%") == "\\A50%\\z"
    assert cs.like_regex("a.b") == "\\Aa\\.b\\z"
    find = _find(filters=[{"column": "status", "op": "like", "value": "op%"}])
    assert find["filter"]["$or"][0] == {"status": {"$regex": "\\Aop.*\\z", "$options": "s"}}


def test_a_decimal_is_compared_as_mongodb_compares_numbers():
    find = _find(filters=[{"column": "total", "op": "lte", "value": {"$decimal": "9.50"}}])
    assert find["filter"] == {"total": {"$lte": {"$numberDecimal": "9.50"}}}


def test_a_timestamp_finer_than_a_millisecond_keeps_exactly_the_statements_documents():
    later = {"$date": "2024-01-01T00:00:00.000500+00:00"}
    ms = 1_704_067_200_000
    lt = _find(filters=[{"column": "placed", "op": "lt", "value": later}])
    assert lt["filter"] == {"placed": {"$lte": {"$date": {"$numberLong": str(ms)}}}}
    gte = _find(filters=[{"column": "placed", "op": "gte", "value": later}])
    assert gte["filter"] == {"placed": {"$gt": {"$date": {"$numberLong": str(ms)}}}}
    eq = _find(filters=[{"column": "placed", "op": "eq", "value": later}])
    assert eq["filter"] == {"placed": {"$in": []}}


def test_a_timestamp_literal_is_read_as_the_columns_type():
    find = _find(filters=[{"column": "placed", "op": "gte", "value": "2024-01-01 00:00:00"}])
    assert find["filter"] == {"placed": {"$gte": {"$date": {"$numberLong": "1704067200000"}}}}


def test_a_date_is_its_utc_day():
    find = _find(filters=[{"column": "due", "op": "eq", "value": {"$day": "2024-01-01"}}])
    start, end = 1_704_067_200_000, 1_704_153_600_000
    assert find["filter"] == {
        "due": {
            "$gte": {"$date": {"$numberLong": str(start)}},
            "$lt": {"$date": {"$numberLong": str(end)}},
        }
    }


def test_filters_are_all_sent():
    find = _find(
        filters=[
            {"column": "order_id", "op": "in", "value": [1, 2]},
            {"column": "total", "op": "gt", "value": 3},
        ]
    )
    assert find["filter"] == {
        "$and": [
            {"order_id": {"$in": [{"$numberLong": "1"}, {"$numberLong": "2"}]}},
            {"total": {"$gt": {"$numberDecimal": "3"}}},
        ]
    }


def test_a_filter_through_a_path_sends_no_limit():
    """A dotted path reaches into arrays of documents, which the worker reads as no value."""
    find = _find(filters=[{"column": "since", "op": "eq", "value": 2001}], limit=3)
    assert find["filter"] == {"customer.since": {"$numberLong": "2001"}}
    assert find["limit"] is None


def test_an_order_mongodb_keeps_is_sent_with_the_limit():
    find = _find(
        order_by=[{"column": "order_id", "descending": True, "nulls_first": False}], limit=4
    )
    assert find["sort"] == [["order_id", -1]]
    assert find["limit"] == 4


def test_an_order_with_nulls_where_mongodb_does_not_put_them_sends_no_limit():
    find = _find(
        order_by=[{"column": "order_id", "descending": False, "nulls_first": False}], limit=4
    )
    assert find["sort"] == []
    assert find["limit"] is None


def test_an_order_on_text_sends_no_limit():
    find = _find(order_by=[{"column": "status", "descending": False, "nulls_first": True}], limit=4)
    assert find["limit"] is None


def test_a_comparison_with_null_is_left_to_the_engine():
    find = _find(filters=[{"column": "order_id", "op": "eq", "value": None}], limit=2)
    assert find["filter"] == {}
    assert find["limit"] is None


def test_an_unknown_column_is_refused_by_name():
    with pytest.raises(cs.ReadRefused, match="nope"):
        _find(columns=["nope"])


def test_an_operator_of_no_mongodb_form_is_refused_by_name():
    with pytest.raises(cs.ReadRefused, match="between"):
        _find(filters=[{"column": "order_id", "op": "between", "value": [1, 2]}])


def test_the_worker_is_given_the_find_as_json():
    code = cs.MongoCode(_config())
    context = _context(filters=[{"column": "order_id", "op": "eq", "value": 1}])
    given = code.read_context("orders", context)
    assert json.loads(given["find"])["filter"] == {"order_id": {"$numberLong": "1"}}
    assert given["filters"] == context["filters"]
