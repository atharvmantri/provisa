# Copyright (c) 2026 Kenneth Stott
# Canary: e1c78944-edf6-4f40-a5e3-2b7ce350037a
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""REQ-1893, REQ-2401: what a row rule, and the view it is on, does with the ids of an ontology table
read at an instant, by the shape of the view and the rule: answered where every instant's numbers
read the same, refused where they need not. The shapes are read from the tree alone; the rows they
answer are ``test_rule_ids_of_one_instant.py``'s."""

# Requirements: REQ-1893, REQ-2401

from __future__ import annotations

import pytest
import sqlglot
from sqlglot import exp

from provisa.compiler.governed_relation import mark_read_now, reads_now
from provisa.compiler.rls import answering_names
from provisa.mv.time_travel import _refuse_ids_across_instants

pytestmark = pytest.mark.unit

_COLUMNS = {
    "_terms": answering_names(["id", "name", "status", "term_domains"], {}),
    "_term_refs": answering_names(["id", "term_id", "column_name", "term_domains"], {}),
    "book": answering_names(["id", "name", "region"], {}),
}


def _judge(body: str, rule: str) -> None:
    """The rule ``rule`` on the view ``body``, read as ``s``, every ontology table it reads at an
    instant."""
    tree = sqlglot.parse_one(f"SELECT s.id FROM ({body}) AS s WHERE {rule}", read="postgres")
    mark_read_now(tree.args["where"].this)
    restated = {
        id(table): {"domain_id": "ontology", "table_name": table.name}
        for table in tree.find_all(exp.Table)
        if table.name in ("_terms", "_term_refs") and not reads_now(table)
    }
    _refuse_ids_across_instants(tree, restated, lambda table: _COLUMNS.get(table.name.lower()))


_ANSWERED = [
    ("SELECT t.id,t.name FROM _terms AS t", "s.name='a'"),
    ("SELECT * FROM _terms AS t", "s.name='a'"),
    ("SELECT * FROM _terms AS t, book AS b", "s.region='r'"),
    ("SELECT t.name FROM _terms AS t ORDER BY t.name LIMIT 1", "s.name='a'"),
    ("SELECT t.name, COUNT(*) AS n FROM _terms AS t GROUP BY t.name, t.id", "s.n=1"),
    (
        "SELECT t.id,t.name FROM _terms AS t UNION SELECT r.term_id,r.column_name FROM _term_refs AS r",
        "s.id IS NOT NULL",
    ),
    (
        "SELECT t.name FROM _terms AS t WHERE EXISTS (SELECT r.term_id FROM _term_refs AS r WHERE r.term_id = t.id)",
        "s.name='a'",
    ),
    ("SELECT t.name, t.id FROM _terms AS t", "s.name IN (SELECT name FROM book WHERE id=5)"),
    ("SELECT name FROM _terms WHERE id IN (SELECT term_id FROM _term_refs)", "s.name='a'"),
    (
        "SELECT name FROM _terms AS t LEFT JOIN _term_refs AS r ON (r.term_id) = ((t.id)) WHERE r.id IS NULL",
        "s.name='a'",
    ),
    (
        "SELECT t.id,t.name FROM _terms AS t",
        "s.name IN (SELECT u.x FROM UNNEST(ARRAY['a']) AS u(x))",
    ),
    ("SELECT t.name, t.id AS k, COUNT(*) AS n FROM _terms AS t GROUP BY 1, 2", "s.name='a'"),
    (
        "SELECT t.name FROM _terms AS t WHERE EXISTS (SELECT * FROM _term_refs AS r WHERE r.term_id=t.id)",
        "s.name='a'",
    ),
    (
        "SELECT t.name, (SELECT COUNT(*) FROM _term_refs AS r WHERE r.term_id=t.id) AS n FROM _terms AS t",
        "s.name='a'",
    ),
]

_REFUSED = [
    ("SELECT * FROM _terms AS t", "s.id=2"),
    ("SELECT * FROM _terms AS t, book AS b", "s.region='r' AND s.id=1"),
    ("SELECT * FROM _terms AS t NATURAL JOIN book AS b", "s.region='r'"),
    ("SELECT t.name FROM _terms AS t(id2,name) WHERE t.id2=2", "s.name='a'"),
    ("SELECT t.id AS name, t.name AS k FROM _terms AS t ORDER BY name LIMIT 1", "s.k='a'"),
    ("SELECT LOWER(t.name) AS k, t.id+1 AS name FROM _terms AS t ORDER BY name LIMIT 1", "s.k='a'"),
    ("SELECT t.name, t.id FROM _terms AS t ORDER BY ALL LIMIT 1", "s.name='a'"),
    (
        "SELECT DISTINCT ON (t.name) t.name, t.status FROM _terms AS t ORDER BY t.name, t.id",
        "s.name='a'",
    ),
    ("SELECT t.name FROM _terms AS t QUALIFY ROW_NUMBER() OVER (ORDER BY t.id)=1", "s.name='a'"),
    (
        "SELECT t.name, ROW_NUMBER() OVER w AS n FROM _terms AS t WINDOW w AS (ORDER BY t.id)",
        "s.n=1",
    ),
    ("SELECT t.name, COUNT(*) AS n FROM _terms AS t GROUP BY t.name, t.id % 2", "s.n=1"),
    ("SELECT t.name FROM _terms AS t WHERE t::text LIKE '(2%'", "s.name='a'"),
    ("SELECT t.name, row_to_json(t) AS j FROM _terms AS t", "s.j IS NOT NULL"),
    ("SELECT t.name FROM _terms AS t WHERE (t).id = 2", "s.name='a'"),
    ("SELECT t.name FROM _terms AS t WHERE (t.id,t.name)=(2,'a')", "s.name='a'"),
    ("SELECT t.name FROM _terms AS t WHERE t.id = ANY(SELECT b.id FROM book AS b)", "s.name='a'"),
    ("SELECT b.name FROM book AS b WHERE b.id IN (SELECT t.id FROM _terms AS t)", "s.name='a'"),
    (
        "SELECT b.name FROM book AS b WHERE id = (SELECT id FROM _terms WHERE name='a')",
        "s.name='a'",
    ),
    ("SELECT t.id FROM _terms AS t UNION ALL SELECT b.id FROM book AS b", "s.id IS NOT NULL"),
    ("SELECT t.id,t.name FROM _terms AS t EXCEPT SELECT b.id,b.name FROM book AS b", "s.name='a'"),
    (
        "SELECT t.id,t.name FROM _terms AS t EXCEPT SELECT r.id,r.column_name FROM _term_refs AS r",
        "s.name='a'",
    ),
    ("SELECT t.* FROM _terms AS t UNION SELECT * FROM book AS b", "s.name='a'"),
    (
        "WITH RECURSIVE c AS (SELECT t.id,t.name FROM _terms AS t UNION ALL SELECT c.id,c.name FROM c) SELECT c.name FROM c WHERE c.id=2",
        "s.name='a'",
    ),
    (
        "WITH c AS (SELECT t.id,t.name FROM _terms AS t) SELECT c.name FROM c JOIN book AS b ON b.id=c.id",
        "s.name='a'",
    ),
    ("SELECT t.name FROM (_terms AS t JOIN book AS b ON true) WHERE b.id=t.id", "s.name='a'"),
    ("SELECT g.name FROM (_terms AS t JOIN book AS b ON true) AS g WHERE g.id=2", "s.name='a'"),
    ("SELECT name FROM _terms WHERE id IN (SELECT id FROM _term_refs)", "s.name='a'"),
    ("SELECT name FROM _terms WHERE id IN (SELECT id FROM book)", "s.name='a'"),
    (
        "SELECT t.name, x.v FROM _terms AS t, LATERAL (SELECT b.region AS v FROM book AS b WHERE b.id=t.id) AS x",
        "s.v='r'",
    ),
    ("SELECT MAX(t.name) FILTER (WHERE t.id=2) AS name FROM _terms AS t", "s.name='a'"),
    ("SELECT t.name FROM _terms AS t WHERE COALESCE(t.id,0) IN (t.id, 3)", "s.name='a'"),
    ("SELECT t.name FROM _terms AS t LIMIT (SELECT MIN(t.id) FROM _terms AS t)", "s.name='a'"),
    ("SELECT FIRST_VALUE(t.name) OVER (ORDER BY t.id) AS n FROM _terms AS t", "s.n='a'"),
    ("SELECT (SELECT MAX(t.id)) FROM _terms AS t", "s.max=2"),
    ("SELECT t.id FROM _terms AS t", "EXISTS (SELECT 1 FROM (VALUES (s.id)) AS v(x) WHERE v.x=2)"),
    (
        "SELECT t.id FROM _terms AS t",
        "EXISTS (SELECT 1 FROM book AS b JOIN (SELECT s.id AS id) AS d USING (id))",
    ),
    ("SELECT t.id FROM _terms AS t", "s::text = '(2)'"),
    ("SELECT t.id FROM _terms AS t", "EXISTS (SELECT s.* INTERSECT SELECT b.id FROM book AS b)"),
    (
        "SELECT t.name, t.id AS k FROM _terms AS t PIVOT (COUNT(status) FOR id IN (1,2))",
        "s.name='a'",
    ),
    (
        "SELECT b.name FROM book AS b WHERE b.id IN (SELECT * FROM (SELECT t.id FROM _terms AS t) AS d)",
        "s.name='a'",
    ),
    (
        "WITH c AS (SELECT MAX(t.id) AS k FROM _terms AS t) SELECT b.name, (SELECT * FROM c) AS k FROM book AS b",
        "s.k=2",
    ),
    (
        "SELECT b.name, (SELECT d.* FROM (SELECT MAX(t.id) FROM _terms AS t) AS d) + 1 AS k FROM book AS b",
        "s.k=2",
    ),
    ("SELECT t.name, generate_series(2, t.id) AS k FROM _terms AS t", "s.name='a'"),
    ("SELECT t.name, unnest(ARRAY[t.id]) AS k FROM _terms AS t", "s.name='a'"),
    ("SELECT t.name, some_rows(t.id) AS k FROM _terms AS t", "s.name='a'"),
    ("SELECT t.name FROM _terms AS t WHERE EXISTS (SELECT generate_series(2, t.id))", "s.name='a'"),
    ("SELECT MIN(t.name) AS name, t.id / 3 AS k FROM _terms AS t GROUP BY 2", "s.name='a'"),
    ("SELECT MIN(t.name) AS name, t.id / 3 AS k FROM _terms AS t GROUP BY k", "s.name='a'"),
    ("SELECT MIN(t.name) AS name, t.id / 3 AS k FROM _terms AS t GROUP BY ALL", "s.name='a'"),
]


@pytest.mark.parametrize(("body", "rule"), _ANSWERED)
def test_ids_every_instant_reads_alike_are_answered(body, rule):
    _judge(body, rule)


@pytest.mark.parametrize(("body", "rule"), _REFUSED)
def test_ids_an_instant_may_read_otherwise_are_refused(body, rule):
    with pytest.raises(ValueError, match="as_of is not read here"):
        _judge(body, rule)
