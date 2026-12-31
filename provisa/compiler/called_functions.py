# Copyright (c) 2026 Kenneth Stott
# Canary: 7f502e60-a813-4b2d-aa7a-837e0cf9ae5d
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""What a statement a role wrote may call (REQ-870, REQ-1156, REQ-1928).

A call is sent on to the source or the engine that runs the statement, as its login, which runs
any function of that name it holds. So every name a statement calls is one of: a function
PostgreSQL ships, one the engine ships, one Provisa defines, or a query command the role may use.
Any other is refused by name (V009): a function of a source that no steward registered is on offer
and not callable (REQ-870), and one registered as a command the role is not assigned reads the
same. A command that changes data is called on its own, never inside a statement (REQ-1928).

The statement is judged as its caller wrote it, before any step puts the model's own SQL in it (a
SQL expression's template, a metric, a view's body, a row rule, a mask): a function named there is
the model's. A call read in FROM is a relation, which V006 judges; here it is judged only against
the commands."""

# Requirements: REQ-870, REQ-1156, REQ-1928

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import NamedTuple

import sqlglot.expressions as exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.dialects.postgres import Postgres

from provisa.compiler import shipped_functions as shipped
from provisa.compiler.operation_function import has_table_form
from provisa.compiler.sql_validator import (
    ValidationViolation,
    not_governed,
    postgres_functions,
)
from provisa.core.command_bindings import binding_name
from provisa.security.mutation_authz import MutationKind, classify_kind
from provisa.transpiler.engine_functions import _NAMED  # pyright: ignore[reportPrivateUsage]
from provisa.transpiler.server_functions import (
    WRITTEN_BEFORE_GOVERNANCE,
    refused_in_a_governed_statement,
)
from provisa.transpiler.xml_syntax import MAPPINGS

#: What PostgreSQL's grammar reads as a call and pg_proc does not list.
_GRAMMAR = frozenset(
    """
    all any array cast coalesce collation cube current_catalog current_date current_role
    current_schema current_time current_timestamp current_user exists extract greatest grouping
    json json_array json_arrayagg json_exists json_object json_objectagg json_query json_scalar
    json_serialize json_table json_value least localtime localtimestamp merge_action normalize
    nullif overlay position rollup row session_user some substring system_user treat trim user
    xmlconcat xmlelement xmlexists xmlforest xmlparse xmlpi xmlroot xmlserialize xmltable
    """.split()
)
#: What Provisa defines: a similarity search (REQ-423), an embedding, a metric's value (REQ-1318),
#: what a Cypher read is lowered to, which every engine has a form of (engine_functions), what the
#: product writes into a statement ahead of its governance, the functions of the subtypes it
#: declares (REQ-2171), and a column form another rule refuses by its own words (column_forms).
_PROVISAS = (
    frozenset({"cosine_similarity", "embed", "metric", "columns"})
    | _NAMED
    | WRITTEN_BEFORE_GOVERNANCE
    | shipped.GEOMETRY
)
#: The schemas PostgreSQL's own functions are called by.
_OWN_SCHEMAS = frozenset({"pg_catalog", "information_schema"})
#: The nodes sqlglot's PostgreSQL writer has a form of that calls a function PostgreSQL does not
#: ship, and the name it calls: judged by it, as a node with no form is by its own.
_SENT_AS: dict[type[exp.Expr], str] = {
    exp.AIForecast: "forecast",
    exp.ArrayAny: "filter",
    exp.ArrayFilter: "filter",
    exp.ArrayInsert: "array_insert",
    exp.ArraySort: "array_sort",
    exp.Columns: "columns",
    exp.DynamicIdentifier: "identifier",
    exp.FeaturesAtTime: "features_at_time",
    exp.GapFill: "gap_fill",
    exp.GenerateBool: "generate_bool",
    exp.GenerateDouble: "generate_double",
    exp.GenerateEmbedding: "generate_embedding",
    exp.GenerateInt: "generate_int",
    exp.GenerateTable: "generate_table",
    exp.GenerateText: "generate_text",
    exp.Hex: "hex",
    exp.Levenshtein: "levenshtein",
    exp.LowerHex: "hex",
    exp.MLForecast: "forecast",
    exp.MapFromEntries: "map_from_entries",
    exp.OpenJSON: "openjson",
    exp.ParseDatetime: "parse_datetime",
    exp.Predict: "predict",
    exp.Struct: "struct",
    exp.UnixSeconds: "timestampdiff",
    exp.VarMap: "map",
    exp.VectorSearch: "vector_search",
    exp.WeightString: "weight_string",
}
#: PostgreSQL's own operators, by name: one of any other name, or of another schema, calls a
#: function of its source.
_OPERATORS = frozenset(
    """
    !! !~ !~* !~~ !~~* # ## #- #> #>> % & && &< &<| &> * *< *<= *<> *= *> *>= + - -> ->> -|- / <
    <-> << <<= <<| <= <> != <@ <^ = > >= >> >>= >^ ? ?# ?& ?- ?-| ?| ?|| @ @-@ @> @? @@ @@@ ^ ^@ |
    |&> |/ |>> || ||/ ~ ~* ~<=~ ~<~ ~= ~>=~ ~>~ ~~ ~~*
    """.split()
)
#: The fields of an anonymous record, ``(ROW(1, 2)).f1``.
_RECORD_FIELD = re.compile(r"f[0-9]+")
#: The implementation kinds a source holds as a function of its own, which an expression calls.
_IN_ITS_SOURCE = "source_procedure"


def name_means(name: str, written_as: str, quoted: bool) -> bool:
    """Whether ``written_as`` names ``name`` as PostgreSQL compares names: exactly where it is
    written in quotes, in any case where it is not."""
    return written_as == name if quoted else written_as.lower() == name.lower()


class Written(NamedTuple):
    """A function's name as a statement writes it."""

    name: str
    quoted: bool
    schema: exp.Expr | None = None

    def means(self, name: str) -> bool:
        """Whether it names ``name`` (:func:`name_means`)."""
        return name_means(name, self.name, self.quoted)


def written(call: exp.Expr) -> Written:
    """The name of the call ``call``, an ``exp.Anonymous``, and the schema it is qualified by."""
    parent = call.parent
    schema = None
    if isinstance(parent, exp.Table) and parent.this is call:
        schema = parent.args.get("db")
    elif isinstance(parent, exp.Dot) and parent.expression is call:
        schema = parent.this.expression if isinstance(parent.this, exp.Dot) else parent.this
        if not isinstance(schema, exp.Identifier):
            schema = None  # (value).f(), DuckDB's f(value)
    elif isinstance(parent, (exp.Filter, exp.WithinGroup)) and parent.this is call:
        # sqlglot reads a qualified call with FILTER or WITHIN GROUP as a column of its schema.
        held = parent.parent
        while isinstance(held, exp.Filter):
            held = held.parent
        if isinstance(held, exp.Column) and held.args.get("table"):
            schema = held.args["table"]
    named = call.this
    return Written(call.name, isinstance(named, exp.Identifier) and bool(named.quoted), schema)


def _same_name(node: exp.Expr, name: str) -> bool:
    quoted = isinstance(node, exp.Identifier) and bool(node.quoted)
    return Written(node.name, quoted).means(name)


@functools.lru_cache(maxsize=32)
def _engine_ships(dialect: str) -> frozenset[str]:
    """The names, in lower case, of the functions the engine of ``dialect`` ships beside
    PostgreSQL's. An engine with no list of its own here is read by the names sqlglot's reader of
    its dialect holds for it."""
    if dialect == "postgres":
        return frozenset()
    if dialect == "duckdb":
        return shipped.DUCKDB
    if dialect == "clickhouse":
        return shipped.CLICKHOUSE | shipped.CLICKHOUSE_AGGREGATES
    if dialect in ("trino", "athena", "presto"):
        return shipped.TRINO
    return frozenset(n.lower() for n in Dialect.get_or_raise(dialect).parser_class.FUNCTIONS)


def _combined(name: str) -> bool:
    """Whether ``name`` is a ClickHouse aggregate with combinators after it (``sumIf``)."""
    if name in shipped.CLICKHOUSE_AGGREGATES:
        return True
    return any(
        name.endswith(end) and _combined(name[: -len(end)])
        for end in shipped.CLICKHOUSE_COMBINATORS
        if len(name) > len(end)
    )


def _served_everywhere(name: str) -> bool:
    return name in postgres_functions() or name in _GRAMMAR or name in _PROVISAS


def is_shipped(name: str, dialect: str) -> bool:
    """Whether the function ``name``, in lower case, is one PostgreSQL or the engine of ``dialect``
    ships, or one Provisa defines."""
    return (
        _served_everywhere(name)
        or name in _engine_ships(dialect)
        or (dialect == "clickhouse" and _combined(name))
        or (dialect == "duckdb" and name in _OPERATORS)  # "~~"(a, b)
    )


@functools.cache
def _read_functions() -> frozenset[type[exp.Expr]]:
    return frozenset(exp.ALL_FUNCTIONS)


def _typed_names(call: exp.Expr) -> tuple[str, ...]:
    """The names, in lower case, of a function sqlglot reads as a node of its own and writes in
    PostgreSQL by name, as it writes one it does not know; () for one it has another form of."""
    kind = type(call)
    if kind not in _read_functions():
        return ()  # Provisa's own reading of PostgreSQL's syntax
    generator = Postgres.Generator
    own = tuple(n.lower() for n in kind.sql_names())  # type: ignore[attr-defined]
    if kind in _SENT_AS:
        return tuple(dict.fromkeys((*own, _SENT_AS[kind])))
    if kind in generator.TRANSFORMS or hasattr(generator, f"{kind.key}_sql"):
        return ()
    return own


@dataclass(frozen=True)
class Commands:
    """The registered commands a statement's calls are judged against. ``every``: all of them;
    ``usable``: those the role may use, an agent not offered to the person asking left out.
    ``transforms``: the names, in lower case, of the column transforms, which the pipeline applies
    where the role may use them and refuses elsewhere (REQ-2131). ``is_column``: whether a name,
    in lower case, is a registered column's."""

    every: tuple[dict, ...]
    usable: tuple[dict, ...]
    transforms: frozenset[str] = frozenset()
    is_column: Callable[[str], bool] = lambda name: False

    def named(self, call: Written) -> list[dict]:
        """The commands ``call`` names: by SQL binding, or by the function its source holds. One
        written in PostgreSQL's own schema is PostgreSQL's."""
        if call.schema is not None and call.schema.name.lower() in _OWN_SCHEMAS:
            return []
        return [c for c in self.every if _names_command(call, c)]


def _names_command(call: Written, command: Mapping) -> bool:
    bound = binding_name(dict(command), "sql")
    if bound is not None:
        if call.schema is not None and Written(
            f"{call.schema.name}.{call.name}", call.quoted
        ).means(bound):
            return True
        if call.means(bound):
            return True
    return _in_its_source(command) and call.means(command["function_name"])


def _in_its_source(command: Mapping) -> bool:
    return command.get("impl_kind", _IN_ITS_SOURCE) == _IN_ITS_SOURCE and bool(
        command.get("function_name")
    )


def _writes(command: Mapping) -> bool:
    return classify_kind(command.get("kind")) is MutationKind.WRITE


def _read_as_relation(call: exp.Expr) -> bool:
    """Whether ``call`` stands where the statement reads a relation, V006's to judge."""
    held = call.parent
    while isinstance(held, exp.Dot):
        held = held.parent
    return isinstance(held, (exp.Table, exp.Lateral))


def _on_its_own(call: exp.Expr) -> bool:
    """Whether the rows of ``call``, read in FROM, are all the statement reads: the command is
    then called once, and its rows are only ordered, cut or filtered."""
    item = call.parent
    if not isinstance(item, exp.Table):
        return False
    root = item.root()
    if [t for t in root.find_all(exp.Table)] != [item]:
        return False
    node: exp.Expr = item
    while isinstance(node.parent, exp.From) and isinstance(node.parent.parent, exp.Select):
        select = node.parent.parent
        if select.args.get("joins") or select.args.get("laterals"):
            return False
        if select is root:
            return True
        if not isinstance(select.parent, exp.Subquery):
            return False
        node = select.parent
    return False


def _unknown(name: str) -> ValidationViolation:
    """The refusal of a function not known: one no steward registered and a command the role may
    not use read the same, so neither is told to exist."""
    return ValidationViolation(
        "V009",
        f"Function {name!r} is not served: it is no function of PostgreSQL or of the engine, and "
        "no command this role may use",
    )


def _of_command(
    call: exp.Expr, name: Written, named: list[dict], commands: Commands
) -> ValidationViolation | None:
    """The refusal of ``call``, which names the commands ``named``; None where the role may make
    it."""
    relation = _read_as_relation(call)
    usable = [c for c in named if any(c is u for u in commands.usable)]
    if not usable:
        # V006 refuses it in FROM, as it refuses a name never registered.
        return None if relation else _unknown(name.name)
    writes = next((c for c in named if _writes(c)), None)
    if writes is not None and not (relation and _on_its_own(call)):
        if writes not in usable:
            return _unknown(name.name)
        return ValidationViolation(
            "V009",
            f"command {name.name!r} writes to its source and is called on its own: it cannot be "
            "composed in a query, a view or a materialized view",
        )
    if relation or any(_answered_later(c) for c in usable):
        return None
    if any(_called_in_its_source(name, c) for c in usable):
        return None
    return ValidationViolation(
        "V009",
        f"command {name.name!r} is not called in an expression: read it in FROM "
        f"(SELECT * FROM {name.name}(...))",
    )


def _answered_later(command: Mapping) -> bool:
    """Whether a later step answers a call of ``command`` in an expression, in its own words: a SQL
    expression is put in its place, a table's read is told the table to read, and an agent is
    refused once for each row (command_localize)."""
    kind = command.get("impl_kind")
    return kind in ("sql_expression", "agent") or has_table_form(dict(command))


def _called_in_its_source(call: Written, command: Mapping) -> bool:
    """Whether ``call``, sent on as it is written, is the function ``command`` registers."""
    if not _in_its_source(command) or not call.means(command["function_name"]):
        return False
    if not call.quoted and command["function_name"] != command["function_name"].lower():
        return False  # unquoted, its source folds it to another name
    return call.schema is None or _same_name(call.schema, command["schema_name"])


def refused_calls(
    tree: exp.Expr, commands: Commands, dialect: Callable[[], str]
) -> list[ValidationViolation]:
    """V009 for each function the statement ``tree`` calls that its role may not. ``tree`` is the
    statement as its caller wrote it, read as written (``sql_validator.READ``) and never changed;
    ``dialect`` gives the engine's, asked for a name PostgreSQL does not ship."""
    refused: dict[str, ValidationViolation] = {}
    for call in tree.find_all(exp.Func):
        if isinstance(call, exp.Anonymous):
            found = _refused_call(call, written(call), commands, dialect)
        else:
            found = _refused_typed(call, commands, dialect)
        if found is not None:
            refused.setdefault(found.message, found)
    return [*refused.values(), *refused_operators(tree)]


def refused_operators(tree: exp.Expr) -> list[ValidationViolation]:
    """V009 for each operator the statement ``tree`` writes as ``OPERATOR(schema.name)`` that is
    not PostgreSQL's: it calls a function of its source, which it does not name."""
    refused = []
    for node in tree.find_all(exp.Operator):
        written_as = str(node.args["operator"])
        schema, _, name = written_as.rpartition(".")
        if schema.strip().strip('"').lower() in ("", "pg_catalog") and name.strip() in _OPERATORS:
            continue
        refused.append(
            ValidationViolation(
                "V009",
                f"Operator {written_as!r} is not served: it is no operator of PostgreSQL",
            )
        )
    return refused


def reads_fields(tree: exp.Expr) -> bool:
    """Whether ``tree`` reads a field of a value, ``(value).name``."""
    return next(_fields(tree), None) is not None


def _fields(tree: exp.Expr) -> Iterator[exp.Dot]:
    """Each ``(value).name`` in ``tree``: a name after a path of names alone is a column's."""
    for dot in tree.find_all(exp.Dot):
        if not isinstance(dot.expression, exp.Identifier):
            continue
        held = dot.this
        while isinstance(held, exp.Dot):
            held = held.this
        if not isinstance(held, (exp.Identifier, exp.Column, exp.Var)):
            yield dot


def refused_fields(tree: exp.Expr, columns: Mapping[str, bool]) -> list[ValidationViolation]:
    """V009 for each ``(value).name`` in the statement ``tree`` that names no field: PostgreSQL
    reads it as the call ``name(value)``. ``columns``: the columns the role is served, by name in
    lower case, and whether one of that name may hold fields of its own, whose names the model does
    not record."""
    found = list(_fields(tree))
    if not found:
        return []
    named = _names_given(tree)
    refused: dict[str, ValidationViolation] = {}
    for dot in found:
        name = dot.expression.name
        low = name.lower()
        if low in columns or low in named or _RECORD_FIELD.fullmatch(low):
            continue
        if any(columns.get(c.name.lower()) for c in dot.this.find_all(exp.Column)):
            continue
        refused.setdefault(low, _unknown(name))
    return list(refused.values())


def _names_given(tree: exp.Expr) -> set[str]:
    """The names, in lower case, the statement itself gives a column or a field, and those of the
    system catalog's relations and of PostgreSQL's functions, where it reads one."""
    named = {a.alias.lower() for a in tree.find_all(exp.Alias)}
    for alias in tree.find_all(exp.TableAlias):
        named.update(c.name.lower() for c in alias.args.get("columns") or ())
    for pair in tree.find_all(exp.PropertyEQ):
        named.add(pair.this.name.lower())
    for kind in tree.find_all(exp.DataType):
        named.update(f.name.lower() for f in kind.find_all(exp.ColumnDef))
    fields = _catalog_fields()
    for table in tree.find_all(exp.Table):
        named |= fields.get(table.name.lower(), frozenset())
    for call in tree.find_all(exp.Func):
        named |= fields.get(call.name.lower(), frozenset())
    return named


@functools.cache
def _catalog_fields() -> dict[str, frozenset[str]]:
    """The columns of each system relation, and the output fields of each function PostgreSQL
    ships, by its name."""
    from provisa.pgcatalog_core.pg17 import RELATIONS  # noqa: PLC0415
    from provisa.pgcatalog_core.pg17_procs import PROCS  # noqa: PLC0415

    fields = {relation: {c[0] for c in columns} for (_, relation), columns in RELATIONS.items()}
    for proc in PROCS:
        modes, names = proc[20], proc[21]
        if modes and names:
            out = {n for n, m in zip(names, modes, strict=True) if m in "obt"}
            fields.setdefault(proc[1], set()).update(out)
    return {name: frozenset(held) for name, held in fields.items()}


def refused_names(tree: exp.Expr) -> list[ValidationViolation]:
    """V009 for each function a graph statement names in a namespace of no language's own, read
    from the tree its translator built: the translator hands on such a name whole
    (``a.b(...)``), and a surface that has no command of it to put there leaves it so. A name the
    translator writes itself, and any in a command's own SQL, is never one word with a dot."""
    names = dict.fromkeys(c.name for c in tree.find_all(exp.Anonymous) if "." in c.name)
    return [_unknown(name) for name in names]


def _refused_call(
    call: exp.Anonymous, name: Written, commands: Commands, dialect: Callable[[], str]
) -> ValidationViolation | None:
    named = commands.named(name)
    if named:
        return _of_command(call, name, named, commands)
    low = name.name.lower()
    if low in commands.transforms and name.schema is None and not name.quoted:
        return None
    if _read_as_relation(call):
        # V006 compares a command's name in any case: one quoted as another name is no command.
        close = commands.named(Written(name.name, False, name.schema))
        return not_governed(call) if close else None
    if low == "columns":
        return None  # a form of the select list, refused as one (V006), whatever it is written of
    if low in MAPPINGS or refused_in_a_governed_statement(low, True) is not None:
        return None  # refused, or served, by its own rule (V006, V007)
    if name.quoted and name.name != low:
        return _unknown(name.name)  # PostgreSQL's and the engine's are named in lower case
    if (
        name.schema is not None
        and name.schema.name.lower() not in _OWN_SCHEMAS
        # DuckDB reads column.upper() as upper(column); whether it is served is V003's to judge.
        and not (dialect() == "duckdb" and commands.is_column(name.schema.name.lower()))
    ):
        return _unknown(f"{name.schema.name}.{name.name}")
    if _served_everywhere(low) or is_shipped(low, dialect()):
        return None
    return _unknown(name.name)


def _refused_typed(
    call: exp.Expr, commands: Commands, dialect: Callable[[], str]
) -> ValidationViolation | None:
    """As :func:`_refused_call`, for a function sqlglot reads as a node of its own."""
    names = _typed_names(call)
    if not names or _read_as_relation(call):
        return None
    if any(n in postgres_functions() or n in _GRAMMAR for n in names):
        return None
    for name in names:
        as_written = Written(name, False)
        named = commands.named(as_written)
        if named:
            return _of_command(call, as_written, named, commands)
    if any(_served_everywhere(n) or is_shipped(n, dialect()) for n in names):
        return None
    return _unknown(names[0])


def commands_of(
    every: Iterable[dict],
    usable: Iterable[dict],
    transforms: Iterable[str] = (),
    is_column: Callable[[str], bool] = lambda name: False,
) -> Commands:
    """:class:`Commands`, each command once: a registry holds one under several names."""
    return Commands(
        _once(every), _once(usable), frozenset(n.lower() for n in transforms), is_column
    )


def _once(commands: Iterable[dict]) -> tuple[dict, ...]:
    return tuple({id(c): c for c in commands}.values())
