# Copyright (c) 2026 Kenneth Stott
# Canary: 4c7e19d2-6a3b-4f58-b0c4-93e5d8f1a276
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A materialized view's rules follow its definition down to the stored columns: what it tests on the
way, what its owner opened when it computes something else, and what it cannot be followed through
(REQ-1922)."""

# Requirements: REQ-1922, REQ-2059, REQ-2153, REQ-2163, REQ-2378

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import delete, insert, select, update

from provisa.core.schema_org import (
    glossary_term_refs,
    registered_tables,
    tracked_functions,
    tracked_webhooks,
)
from tests.unit.test_rebuild_overtaken import _ask, state  # noqa: F401
from tests.unit.test_view_rules_through_sql import (  # noqa: F401
    GONE,
    READ,
    SOURCE,
    _mail,
    _raw,
    _withheld,
    _withheld_from_reader_alone,
    org,
)
from tests.unit.test_view_source_rules import _column, _masked, _table, _view

pytestmark = pytest.mark.unit

C = "sales.customers"
GUESSES = _table("guesses", _column("guess"))
STARTS = _view(
    "starts", f"SELECT id FROM {C} WHERE email LIKE 'a%'", _column("id"), materialize=False
)

TESTS_A_MASKED_COLUMN = {
    "exists_cte": f"WITH p AS (SELECT id FROM {C} WHERE email LIKE 'a%') "
    f"SELECT EXISTS (SELECT 1 FROM p WHERE p.id = c.id) AS x FROM {C} c",
    "exists_plain_view": f"SELECT EXISTS (SELECT 1 FROM sales.view_starts p WHERE p.id = c.id) AS x FROM {C} c",
    "in_plain_view": f"SELECT c.id IN (SELECT id FROM sales.view_starts) AS x FROM {C} c",
    "in_derived": f"SELECT c.id IN (SELECT id FROM (SELECT id FROM {C} WHERE email LIKE 'a%') p) AS x FROM {C} c",
    "count_of_cte": f"WITH p AS (SELECT id FROM {C} WHERE email LIKE 'a%') SELECT (SELECT count(*) FROM p) AS x",
    "left_join_cte": f"WITH p AS (SELECT id FROM {C} WHERE email LIKE 'a%') "
    f"SELECT p.id IS NOT NULL AS x FROM {C} c LEFT JOIN p ON p.id = c.id",
    "join_values": f"SELECT g.guess AS x FROM {C} c JOIN (VALUES ('ada')) AS g(guess) ON g.guess = c.email",
    "join_table": f"SELECT g.guess AS x FROM {C} c JOIN sales.guesses g ON g.guess = c.email",
    "join_using": f"SELECT g.region AS x FROM {C} c JOIN (SELECT guess AS email, guess AS region FROM sales.guesses) g USING (email)",
    "join_natural": f"SELECT g.y AS x FROM {C} c NATURAL JOIN (SELECT guess AS email, guess AS y FROM sales.guesses) g",
    "where": f"SELECT region AS x FROM {C} WHERE email LIKE 'a%'",
    "where_in_view": "SELECT id AS x FROM sales.view_starts",
    "where_exists": f"SELECT region AS x FROM {C} c WHERE EXISTS (SELECT 1 FROM {C} i WHERE i.email = c.region)",
    "having": f"SELECT region AS x FROM {C} GROUP BY region HAVING max(email) LIKE 'a%'",
    "group_by": f"SELECT count(*) AS x FROM {C} GROUP BY email",
    "group_by_place": f"SELECT count(*) AS x, email AS y FROM {C} GROUP BY 2",
    "order_limit": f"SELECT region AS x FROM {C} ORDER BY email LIMIT 1",
    "order_inside": f"SELECT x FROM (SELECT region AS x FROM {C} ORDER BY email) t LIMIT 1",
    "distinct_on": f"SELECT DISTINCT ON (email) region AS x FROM {C}",
    "except": f"SELECT region AS x, id AS y FROM {C} EXCEPT SELECT region, email FROM {C}",
    "union_branch": f"SELECT region AS x FROM {C} UNION ALL SELECT region FROM {C} WHERE email = 'ada'",
    "column_list": f"SELECT v AS x FROM (SELECT region FROM {C} WHERE email LIKE 'a%') AS t(v)",
    "grouped_join": f"SELECT g.guess AS x FROM ({C} c JOIN sales.guesses g ON g.guess = c.email)",
    "lateral": f"SELECT l.y AS x FROM {C} c CROSS JOIN LATERAL (SELECT c.region AS y WHERE c.email = 'ada') l",
    "filter": f"SELECT count(*) FILTER (WHERE email LIKE 'a%') AS x FROM {C}",
    "window": f"SELECT row_number() OVER (ORDER BY email) AS x FROM {C}",
    "recursive": f"WITH RECURSIVE r AS (SELECT id AS x FROM {C} WHERE email = 'ada' "
    "UNION ALL SELECT x FROM r WHERE false) SELECT x FROM r",
}


def _over(sql: str, source: dict = SOURCE) -> dict[str, Any]:
    more = [_column("y")] if " AS y" in sql.split(" FROM ")[0] else []
    return _raw([source, GUESSES], [STARTS, _mail(sql, *more)])


@pytest.mark.parametrize("shape", TESTS_A_MASKED_COLUMN)
async def test_what_is_tested_on_the_way_masks_what_is_read(org, shape):  # noqa: F811
    await org.load(_over(TESTS_A_MASKED_COLUMN[shape]))
    assert org.alone()
    await _withheld_from_reader_alone()


FILTERS = [
    "join_values", "join_table", "join_using", "join_natural", "where", "where_in_view",
    "where_exists", "having", "except", "union_branch", "recursive", "column_list", "grouped_join",
    "lateral",
]  # fmt: skip


@pytest.mark.parametrize("read", ["SELECT count(*) AS n FROM sales.view_mail", "through"])
@pytest.mark.parametrize("shape", FILTERS)
async def test_the_number_of_rows_a_masked_column_keeps_is_withheld(org, shape, read):  # noqa: F811
    """A guess at a masked value, asked of how many rows the view has."""
    raw = _over(TESTS_A_MASKED_COLUMN[shape])
    count = "SELECT count(*) AS n FROM sales.view_mail"
    raw["views"].append(_view("rows", count, _column("n")))
    await org.load(raw)
    assert org.alone()
    said = "SELECT n FROM sales.view_rows" if read == "through" else read
    assert (await _ask("reader", said)).startswith("refused")
    assert not (await _ask("steward", said)).startswith("refused")


async def test_a_view_grouped_by_a_masked_column_is_read_masked(org):  # noqa: F811
    """Its rows are one for each value, none kept or left out: masked whole, and not hidden."""
    await org.load(_over(f"SELECT email AS x, count(*) AS y FROM {C} GROUP BY email"))
    assert "'****' AS \"x\"" in await _ask("reader", READ)


@pytest.mark.parametrize("shape", TESTS_A_MASKED_COLUMN)
async def test_what_is_tested_on_the_way_hides_what_is_read(org, shape):  # noqa: F811
    hidden = _table(
        "customers", _column("id"), _column("region"), _column("email", readers=["steward"])
    )
    await org.load(_over(TESTS_A_MASKED_COLUMN[shape], hidden))
    assert org.alone()
    await _withheld_from_reader_alone()


FROM_A_MASKED_COLUMN = {
    "unnest": f"SELECT u.v AS x FROM {C} c, unnest(string_to_array(c.email, '@')) AS u(v)",
    "series": f"SELECT n AS x FROM {C} c, generate_series(1, length(c.email)) AS s(n)",
    "lateral_series": f"SELECT n AS x FROM {C} c CROSS JOIN LATERAL generate_series(1, length(c.email)) AS s(n)",
    "json": f"SELECT e.value AS x FROM {C} c, json_array_elements_text(c.email::json) AS e(value)",
    "lateral_json": f"SELECT e.value AS x FROM {C} c CROSS JOIN LATERAL json_array_elements_text(c.email::json) AS e(value)",
    "unnest_count": f"SELECT count(*) AS x FROM {C} c, unnest(string_to_array(c.email, '@')) AS u(v)",
    "series_count": f"SELECT count(*) AS x FROM {C} c, generate_series(1, length(c.email)) AS s(n)",
}


@pytest.mark.parametrize("shape", FROM_A_MASKED_COLUMN)
async def test_rows_made_of_a_masked_column_are_masked_or_judged_by_it(org, shape):  # noqa: F811
    await org.load(_over(FROM_A_MASKED_COLUMN[shape]))
    assert not org.alone() or _withheld(await _ask("reader", READ))


OPEN = {
    "where_open": f"SELECT region AS x FROM {C} WHERE id LIKE 'a%'",
    "item_beside": f"SELECT region AS x, EXISTS (SELECT 1 FROM {C} i WHERE i.email = c.region) AS y FROM {C} c",
    "order_of_all": f"SELECT region AS x FROM {C} ORDER BY email",
    "cte_not_read": f"WITH p AS (SELECT id FROM {C} WHERE email = 'a') SELECT region AS x FROM {C}",
}


@pytest.mark.parametrize("shape", OPEN)
async def test_what_tells_nothing_of_a_masked_column_stays_open(org, shape):  # noqa: F811
    await org.load(_over(OPEN[shape]))
    assert org.alone()
    assert not _withheld(await _ask("reader", READ))


GUESSED = {
    "id": "guessed",
    "source_table_id": "guesses",
    "target_table_id": "customers",
    "source_column": "guess",
    "target_column": "email",
    "cardinality": "many-to-one",
}


async def test_the_key_of_a_registered_relationship_relates_rows(org):  # noqa: F811
    raw = _raw(
        [SOURCE, GUESSES],
        [_mail(f"SELECT g.guess AS x FROM {C} c JOIN sales.guesses g ON g.guess = c.email")],
        relationships=[GUESSED],
    )
    await org.load(raw)
    assert org.alone()
    assert not _withheld(await _ask("reader", READ))


@pytest.mark.parametrize(
    ("one", "two"),
    [
        ("left(email, 1)", "max(email)"),
        ("count(email)", "string_agg(email, ',')"),
        ("left(email, 1)", "email || ''"),
        ("left(email, 1)", "left(email, 9)"),
    ],
)
@pytest.mark.parametrize("how", ["save", "load", "through"])
async def test_what_the_owner_opened_is_closed_when_it_computes_something_else(
    org, how, one, two  # noqa: F811
):  # fmt: skip
    def raw(computed: str) -> dict[str, Any]:
        if how != "through":
            return _raw([SOURCE], [_mail(f"SELECT {computed} AS x FROM {C}")])
        mid = _view("mid", f"SELECT {computed} AS m FROM {C}", _column("m"), materialize=False)
        return _raw([SOURCE], [mid, _mail("SELECT m AS x FROM sales.view_mid")])

    await org.load(raw(one))
    await _withheld_from_reader_alone()
    await org.owner_sets(raw(one), masks=[])
    assert not _withheld(await _ask("reader", READ))
    if how == "load":
        await org.load(raw(two))
    else:
        await org.save(raw(two), "view_mid" if how == "through" else "view_mail")
    assert org.alone()
    await _withheld_from_reader_alone()


async def test_what_the_owner_opened_is_closed_when_two_columns_change_places(org):  # noqa: F811
    def raw(p: str, q: str) -> dict[str, Any]:
        mid = _view(
            "mid", f"SELECT {p} AS p, {q} AS q FROM {C}", _column("p"), _column("q"),
            materialize=False,
        )  # fmt: skip
        return _raw([SOURCE], [mid, _mail("SELECT left(p, 1) || q AS x FROM sales.view_mid")])

    await org.load(raw("email", "region"))
    await org.owner_sets(raw("email", "region"), masks=[])
    await org.save(raw("region", "email"), "view_mid")
    await _withheld_from_reader_alone()


@pytest.mark.parametrize("how", ["load", "save"])
async def test_a_computed_source_column_redefined_is_another_column(org, how):  # noqa: F811
    def raw(expression: str) -> dict[str, Any]:
        source = {**SOURCE, "computed_columns": [{"name": "c", "expression": expression}]}
        return _raw([source], [_mail(f"SELECT c AS x FROM {C}")])

    await org.load(raw("upper(region)"))
    assert not _withheld(await _ask("reader", READ))
    await (
        org.load(raw("upper(email)"))
        if how == "load"
        else org.save(raw("upper(email)"), "customers")
    )
    assert org.alone()
    await _withheld_from_reader_alone()


async def test_a_column_hidden_in_a_domain_under_the_readers_is_hidden(org):  # noqa: F811
    source = {**_table("customers", _column("email", readers=["steward"])), "domain_id": "eu"}
    raw = _raw([source], [_mail("SELECT email AS x FROM eu.customers")])
    raw["domains"].append({"id": "eu", "parent_domain_id": "sales"})
    await org.load(raw)
    assert org.alone()
    await _withheld_from_reader_alone()


@pytest.mark.parametrize("how", ["load", "save"])
async def test_a_source_column_of_its_own_domains_roles_is_hidden_from_the_others(org, how):  # noqa: F811
    source = _table(
        "customers", _column("id"), _column("email", readers=["steward"], scope="own-domain")
    )
    raw = _raw([source], [_mail(f"SELECT email AS x FROM {C}")])
    if how == "load":
        await org.load(raw)
    else:
        await org.load(_raw([source], []))
        await org.save(raw)
    assert org.alone()
    await _withheld_from_reader_alone()


async def test_a_count_of_a_table_hidden_whole_is_hidden(org):  # noqa: F811
    source = _table("customers", _column("email", readers=["steward"]))
    await org.load(_raw([source], [_mail(f"SELECT count(*) AS x FROM {C}")]))
    assert org.alone()
    await _withheld_from_reader_alone()


CALLS = {
    "column": "SELECT pay AS x FROM pays()",
    "through": "SELECT m AS x FROM sales.view_mid",
    "in_domain": "SELECT pay AS x FROM hr.pays()",
    "count": "SELECT count(*) AS x FROM pays()",
    "exists": f"SELECT region AS x FROM {C} WHERE EXISTS (SELECT 1 FROM pays() p WHERE p.pay > '1')",
    "webhook": "SELECT count(*) AS x FROM rings()",
    "not_known": "SELECT count(*) AS x FROM nobody_knows()",
    "file": "SELECT count(*) AS x FROM read_csv('/etc/hosts')",
    "lateral": f"SELECT c.id AS x FROM {C} c CROSS JOIN LATERAL read_csv(c.id) f",
}


@pytest.mark.parametrize("shape", CALLS)
async def test_a_view_of_a_command_that_is_no_code_command_stays_judged_by_its_sources(org, shape):  # noqa: F811
    await org.load(_raw([SOURCE], []))
    gives = [{"name": "pay", "type": "varchar"}]
    async with org.state.model_db.acquire() as conn:
        await conn.execute_core(
            insert(tracked_functions).values(
                name="pays", source_id="crm", schema_name="public", function_name="pays",
                returns="", domain_id="hr", visible_to=["steward"], arguments=[], kind="query",
                output_columns=gives,
            )
        )  # fmt: skip
        await conn.execute_core(
            insert(tracked_webhooks).values(
                name="rings", url="https://h.test/", method="GET", domain_id="hr",
                visible_to=["steward"], arguments=[], kind="query", inline_return_type=gives,
            )
        )  # fmt: skip
    mid = _view("mid", "SELECT pay AS m FROM pays()", _column("m"), materialize=False)
    await org.save(_raw([SOURCE], [mid]), "view_mid")
    await org.save(_raw([SOURCE], [mid, _mail(CALLS[shape])]))
    assert not org.alone()


@pytest.mark.parametrize("why", ["retired", "json_key"])
async def test_a_relationship_not_served_relates_no_rows(org, why):  # noqa: F811
    from provisa.core.schema_org import relationships

    raw = _raw(
        [SOURCE, GUESSES],
        [_mail(f"SELECT g.guess AS x FROM {C} c JOIN sales.guesses g ON g.guess = c.email")],
        relationships=[GUESSED],
    )
    without = {**raw, "views": []}
    await org.load(without)
    async with org.state.model_db.acquire() as conn:
        values = {"retired": True} if why == "retired" else {"source_json_key": "k"}
        await conn.execute_core(update(relationships).values(**values))
    await org.save(raw)
    [(masks, _record)] = await _rules(org)
    assert masks[0]["to"] == ["reader"]


REGEX = {"type": "regex", "pattern": "^(.).*$", "replace": "$1****"}


@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("how", ["load", "save"])
@pytest.mark.parametrize("data_type", ["integer", "timestamp", "boolean"])
async def test_a_mask_is_fitted_again_to_the_type_a_column_is_given(org, how, data_type, opened):  # noqa: F811
    source = _table("customers", _column("id"), _column("email", _masked(REGEX)))

    def raw(kind: str) -> dict[str, Any]:
        view = _mail(f"SELECT email AS x FROM {C}")
        view["columns"][0]["data_type"] = kind
        return _raw([source], [view])

    await org.load(raw("varchar"))
    if opened:
        await org.owner_sets(raw("varchar"), masks=[])
    changed = raw(data_type)
    if how == "load":
        await org.load(changed)
    else:
        changed["views"][0]["columns"][0]["masks"] = await _masks(
            org
        )  # the save sends what it read
        await org.save(changed)
    assert org.alone()
    [(masks, record)] = await _rules(org)
    assert bool(masks) is not opened
    assert all(m["mask"] is None or m["mask"]["type"] == "constant" for m in masks)
    assert not (await _ask("reader", READ)).startswith("refused")
    # What it was given is no choice of its owner's in its new type either.
    assert (record["masks"] == [{"to": m["to"], "mask": m["mask"]} for m in masks]) is not opened


async def _rules(org) -> list[tuple[list[dict], dict]]:  # noqa: F811
    from provisa.core.schema_org import table_columns

    async with org.state.model_db.acquire() as conn:
        rows = await conn.execute_core(
            select(table_columns.c.masks, table_columns.c.rules_from)
            .join(registered_tables, registered_tables.c.id == table_columns.c.table_id)
            .where(registered_tables.c.table_name == "view_mail")
        )
        return [(r.masks, r.rules_from) for r in rows.fetchall()]


async def _masks(org) -> list[dict]:  # noqa: F811
    return (await _rules(org))[0][0]


async def _bound(org, table: str, column: str, terms: tuple | None = None) -> tuple:  # noqa: F811
    """``table`` bound to the ontology Class person, its ``column`` the mail address."""
    from tests.unit.test_entity_attributes_from_term import _ref, _term

    async with org.state.model_db.acquire() as conn:
        found = select(registered_tables.c.id).where(registered_tables.c.table_name == table)
        table_id = (await conn.execute_core(found)).scalar_one()
        person, mail = terms or (await _term(conn, "person"), await _term(conn, "mail address"))
        await conn.execute_core(
            update(registered_tables)
            .where(registered_tables.c.id == table_id)
            .values(class_term_id=person)
        )
        refs = glossary_term_refs.c
        await conn.execute_core(
            delete(glossary_term_refs).where(refs.table_id == table_id, refs.column_name == column)
        )
        await _ref(conn, mail, table_id, column)
    return person, mail


@pytest.mark.parametrize("given", ["mail_address", "count(*)"])
async def test_a_table_bound_to_a_class_later_is_asked_of_the_views_author(org, given):  # noqa: F811
    plain = _table("customers", _column("id"), _column("email"))
    staff = {**_table("staff", _column("id"), _column("pay")), "domain_id": "hr"}
    other = _table("orders", _column("id"))
    view = _mail(f"SELECT {given} AS x FROM ontology.person")
    raw = _raw([plain, staff, other], [view])
    await org.load(_raw([plain, staff, other], []))
    terms = await _bound(org, "customers", "email")
    await org.save(raw, author=["reader"])
    assert org.alone()
    await _bound(org, "staff", "pay", terms)
    await org.build(raw)
    assert not org.alone()
    await org.save(raw, "orders")  # by one who reaches hr, for one who does not
    assert not org.alone()
    # Once its author reaches it, the view is given its rules by the build that follows.
    for role in raw["roles"]:
        role["domain_access"] = ["sales", "hr"]
    async with org.state.model_db.acquire() as conn:
        from provisa.core.schema_org import roles

        await conn.execute_core(update(roles).values(domain_access=["sales", "hr"]))
    await org.build(raw)
    assert org.alone()


async def test_a_table_bound_to_a_class_later_gives_the_view_its_rules(org):  # noqa: F811
    """The binding alone: the view's author reaches the table's domain."""
    plain = _table("customers", _column("id"), _column("email"))
    leads = _table("leads", _column("id"), _column("mail", _masked(GONE)))
    raw = _raw([plain, leads], [_mail("SELECT mail_address AS x FROM ontology.person")])
    await org.load(_raw([plain, leads], []))
    terms = await _bound(org, "customers", "email")
    await org.save(raw, author=["reader"])
    assert org.alone()
    assert not _withheld(await _ask("reader", READ))
    await _bound(org, "leads", "mail", terms)
    await org.build(raw)
    assert org.alone()
    await _withheld_from_reader_alone()


async def test_a_build_with_nothing_to_settle_writes_nothing(org):  # noqa: F811
    from provisa.core import model_change
    from provisa.mv.source_rules import settle

    raw = _raw([SOURCE], [_mail(f"SELECT email AS x FROM {C}")])
    raw["views"].append(_view("late", "SELECT id AS y FROM sales.later", _column("y")))
    await org.load(raw)
    async with org.state.model_db.acquire() as conn, model_change.scope("test") as current:
        await settle(conn)
        assert not current.written
