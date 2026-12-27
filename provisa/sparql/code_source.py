# Copyright (c) 2026 Kenneth Stott
# Canary: 5b0e7c3a-91d4-4f62-8a1e-c47d2f86b913
#
# This source code is licensed under the Business Source License 1.1
# found in the LICENSE file in the root directory of this source tree.
#
# NOTICE: Use of this software for training artificial intelligence or
# machine learning models is strictly prohibited without explicit written
# permission from the copyright holder.

"""A SPARQL source read live through a built-in code source (REQ-2491, REQ-2267), served by
Provisa's Rust worker (rust/connectors/src/sparql.rs), which is given what it serves as data.

LIVE IS THE SOURCE'S CHOICE (REQ-2491 (4)). A SPARQL table is defined by its own SELECT, which a
live read runs again on every read, so a source is read live only when it asks to be read in place
(``federation_hints.reach: scan``, :func:`provisa.codesource.languages.served_by_code`); a source
that does not is a refreshed copy, read by the API caller as before, and has no code.

THE CODE. :func:`write_code` writes the code's configuration (``sparql_source.json``): the endpoint
(its reference resolved by the server, as an OpenAPI source's address is), the credential the
source declares (its token or password as the declared secret it is read from at each call, never
its value: provisa/codesource/credentials.py), and the tables. The tables are the source's
registered ones (its ``api_endpoints`` rows): each one's SELECT and its columns, the variables it
binds, typed as registered. An inferred table of the source's reasoner (provisa/sparql/reasoning)
is reasoned in Python and is no table of the code: it stays a copy (``serves_as_table``). The code
is written only from the control plane's rows, so every server sharing it writes the same code.

THE READS. A read's filters, order, limit and columns (its read context, REQ-2100) are compiled by
:func:`compiled_read` into the table's SELECT wrapped as provisa/sparql/pushdown.py wraps it
(REQ-2138, REQ-2490): each filter the endpoint compares as the engine does becomes a FILTER, the
order a key the endpoint orders as the engine does becomes an ORDER BY, and the LIMIT is sent only
when every filter and the whole order were. The statement applies every condition, its order and
its limit to the rows again, so what is not pushed is applied there and pushing never changes the
answer. The worker POSTs the query as the API caller does (SPARQL 1.1 Protocol, form-encoded) and
types each binding's value as the API caller's flattener does.
"""

# Requirements: REQ-2491, REQ-2490, REQ-2138, REQ-2267
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from provisa.api_source.models import ApiColumnType

if TYPE_CHECKING:
    from provisa.api_source.models import ApiEndpoint
    from provisa.codesource.manifest import Manifest
    from provisa.codesource.worker import HostCommand
    from provisa.core.auth_models import ApiAuth

#: The code's configuration: all a source's code directory holds.
CONFIG_FILE = "sparql_source.json"
#: The fields the configuration gives; :func:`load_config` refuses one without any by name.
CONFIG_FIELDS = ("source_id", "endpoint", "auth", "tables")
#: The context keys every read context gives (codehost.residual.read_context).
CONTEXT_KEYS = ("filters", "order_by", "limit", "columns")
#: The normalizer of a table its SELECT answers; an inferred table's is the reasoner's.
SELECT_NORMALIZER = "sparql_bindings"


class ConfigRefused(ValueError):
    """The SPARQL code source's configuration lacks a field it must give."""


class ReadRefused(ValueError):
    """A read context the SPARQL query cannot be compiled from: named, never read whole."""


# -- the source -----------------------------------------------------------------------------------


def _auth_dict(auth: ApiAuth | None) -> dict | None:
    """The credential ``auth`` as the code is written with it: its kind and its parts as held."""
    from provisa.core.auth_models import ApiAuthBasic, ApiAuthBearer

    if auth is None:
        return None
    if isinstance(auth, ApiAuthBearer):
        return {"type": "bearer", "token": auth.token}
    if isinstance(auth, ApiAuthBasic):
        return {"type": "basic", "username": auth.username, "password": auth.password}
    raise ConfigRefused(f"a SPARQL source's credential is bearer or basic, not {auth!r}")


def _held(auth: dict | None, source: str) -> tuple[dict | None, dict[str, str]]:
    from provisa.codesource.credentials import held_as_reference

    field = None if auth is None else ("token" if auth["type"] == "bearer" else "password")
    return held_as_reference(auth, field, source)


def declared_secrets(source_id: str, auth: dict | None) -> dict[str, str]:
    """REQ-2267: the ``secrets`` the source's mapping declares for its credential, the reference
    as configured; refused by name when the token or password is not a reference."""
    return _held(auth, f"the SPARQL source {source_id!r}")[1]


def table_of(endpoint: ApiEndpoint) -> dict | None:
    """The code's table of a registered SPARQL table (its endpoint): its SELECT and the columns it
    binds, each a variable and the type it is registered as. None for an inferred table, which
    the source's reasoner answers, not its SELECT."""
    if endpoint.response_normalizer != SELECT_NORMALIZER or not endpoint.query_template:
        return None
    return {
        "query": endpoint.query_template,
        "columns": [
            {"name": c.name, "type": c.type.value} for c in endpoint.columns if c.param_type is None
        ],
    }


def configuration(
    source_id: str, endpoint_url: str, auth: dict | None, endpoints: list[ApiEndpoint]
) -> dict:
    """The code's configuration: the source, its endpoint, the credential as configured (its
    references, None where the source declares none) and each table its SELECT answers, by
    name."""
    tables = {e.table_name: t for e in endpoints if (t := table_of(e)) is not None}
    return {
        "source_id": source_id,
        "endpoint": endpoint_url,
        "auth": auth,
        "tables": dict(sorted(tables.items())),
    }


def _checked(config: dict) -> dict:
    missing = [f for f in CONFIG_FIELDS if f not in config]
    if missing:
        raise ConfigRefused(f"the SPARQL code source's configuration lacks {', '.join(missing)}")
    return config


def write_code(code_dir: Path, source_id: str, config: dict) -> Path:
    """The code source's code in ``code_dir``: ``config``, which Provisa's Rust worker serves the
    source from. Its token or password is written as the declared secret it is read from, never
    as a value or a reference."""
    _checked(config)
    held, _ = _held(config["auth"], f"the SPARQL source {source_id!r}")
    code_dir.mkdir(parents=True, exist_ok=True)
    (code_dir / CONFIG_FILE).write_text(json.dumps({**config, "auth": held}, sort_keys=True))
    return code_dir


def load_config(code_dir: Path) -> dict:
    """The configuration :func:`write_code` wrote in ``code_dir``."""
    return _checked(json.loads((code_dir / CONFIG_FILE).read_text()))


async def written_configuration(source_id: str, mapping: dict, reached: Any) -> dict:
    """REQ-2491: the configuration of the SPARQL source ``source_id``, of its row as ``reached``
    gives it (its endpoint in ``host``, its username and password reference) and its ``mapping``
    (its credential's kind), its tables its registered ones as the control plane holds them. A
    source reading Provisa's own endpoint with no credential is refused by name, as the API
    caller refuses it."""
    from provisa.api.app import state
    from provisa.api_source.loader import load_api_sources
    from provisa.core.secrets_store import resolved_credential
    from provisa.sparql.source import require_credential, sparql_auth

    auth = sparql_auth(source_id, mapping, reached.username, reached.password)
    require_credential(source_id, reached.host, auth)
    pool = state.model_db
    assert pool is not None, "the control plane is opened before a schema build writes code"
    async with pool.acquire() as conn:
        endpoints, _ = await load_api_sources(conn, {})
    mine = [e for (sid, _), e in sorted(endpoints.items()) if sid == source_id]
    # The address as the API caller calls it: a reference in it resolved here, as an OpenAPI
    # source's is (the worker is given PATH only).
    url = await resolved_credential(reached.host)
    return configuration(source_id, url, _auth_dict(auth), mine)


# -- the declarations -----------------------------------------------------------------------------

#: How the worker reads a binding's value as a column of each registered type, and what such a
#: column declares (codesource.manifest).
_DECODINGS: dict[str, tuple[str, dict]] = {
    ApiColumnType.string.value: ("text", {"kind": "string"}),
    ApiColumnType.integer.value: ("integer", {"kind": "number", "integer": True}),
    ApiColumnType.number.value: ("number", {"kind": "number"}),
    ApiColumnType.boolean.value: ("boolean", {"kind": "boolean"}),
    ApiColumnType.date.value: ("date", {"kind": "day"}),
    ApiColumnType.timestamp.value: ("timestamp", {"kind": "date"}),
    # A jsonb column of a binding holds its value's text (api_source.flattener).
    ApiColumnType.jsonb.value: ("text", {"kind": "string"}),
}


def _table_export(name: str, row: str) -> dict:
    context = {
        "name": "context",
        "optional": False,
        "rest": False,
        "type": {"kind": "ref", "name": "ReadContext"},
    }
    return {
        "name": name,
        "tags": ["table"],
        "tag_arguments": [],
        "description": "",
        "signatures": [
            {
                "parameters": [context],
                "returns": {"kind": "array", "element": {"kind": "ref", "name": row}},
            }
        ],
        "handler": "serve_table",
    }


def declarations(config: dict) -> dict:
    """What the code declares: each table a function taking its read context, its rows the
    variables its SELECT binds, typed as registered, each value nullable (an unbound variable)."""
    types: dict[str, dict] = {}
    exports: list[dict] = []
    for name, table in config["tables"].items():
        row = f"{name}_row"
        types[row] = {
            "name": row,
            "fields": [
                {
                    "name": c["name"],
                    "optional": False,
                    "default": False,
                    "type": {
                        "kind": "union",
                        "members": [_DECODINGS[c["type"]][1], {"kind": "null"}],
                    },
                    "description": "",
                }
                for c in table["columns"]
            ],
        }
        exports.append(_table_export(name, row))
    return {
        "exports": exports,
        "types": dict(sorted(types.items())),
        "relationships": [],
        "diagnostics": [],
    }


def operations(config: dict) -> dict:
    """What the worker serves the source from: the endpoint, the credential with its secret
    declared, who is asking (sparql_headers), and how each table's columns are read."""
    from provisa.core.demo_bundles import running_provisa

    return {
        "type": "sparql",
        "source_id": config["source_id"],
        "endpoint": config["endpoint"],
        "auth": config["auth"],
        "user_agent": f"Provisa/{running_provisa()} (https://provisa.dev)",
        "tables": {
            name: {"columns": {c["name"]: _DECODINGS[c["type"]][0] for c in table["columns"]}}
            for name, table in config["tables"].items()
        },
    }


# -- the reads ------------------------------------------------------------------------------------


def compiled_read(config: dict, export: str, context: dict | None) -> str:
    """REQ-2491 (3), REQ-2490: the query reading ``export``'s rows as ``context`` (its read
    context) asks: the table's SELECT with every filter, the order and the limit the endpoint
    answers as the engine does, projecting the columns read. The SELECT as registered when
    nothing narrows it."""
    from provisa.codesource.worker import decode
    from provisa.sparql.pushdown import order_key, pushed_filter, wrapped

    if context is None or any(k not in context for k in CONTEXT_KEYS):
        raise ReadRefused(
            f"{export}: a SPARQL table is read with its read context, not {context!r}"
        )
    table = config["tables"][export]
    kinds = {c["name"]: ApiColumnType(c["type"]) for c in table["columns"]}
    named = [
        *context["columns"],
        *(f["column"] for f in context["filters"]),
        *(k["column"] for k in context["order_by"]),
    ]
    unknown = sorted({n for n in named if n not in kinds})
    if unknown:
        raise ReadRefused(f"{export} has no column {', '.join(unknown)}")
    filters: list[str] = []
    every_one = True
    for given in context["filters"]:
        column = given["column"]
        pushed = pushed_filter(column, kinds[column], given["op"], decode(given["value"]))
        if pushed is None:
            every_one = False  # applied by the statement alone, and then the limit is too
        else:
            filters.append(pushed)
    keys = [
        order_key(k["column"], kinds[k["column"]], bool(k["descending"]), bool(k["nulls_first"]))
        for k in context["order_by"]
    ]
    order = [k for k in keys if k is not None] if keys and None not in keys else None
    whole_order = not context["order_by"] or order is not None
    limit = decode(context["limit"]) if every_one and whole_order else None
    read = list(context["columns"])
    if not filters and order is None and limit is None and read == list(kinds):
        return table["query"]
    # A read of no column (a count of rows) still reads every row: each binding of the SELECT.
    variables = read if read and read != list(kinds) else None
    return wrapped(table["query"], filters, order, None if limit is None else int(limit), variables)


@dataclass(frozen=True)
class SparqlCode:
    """One SPARQL source's code: the configuration :func:`write_code` wrote."""

    config: dict

    @classmethod
    def load(cls, directory: Path) -> SparqlCode:
        return cls(load_config(directory))

    def declarations(self) -> dict:
        return declarations(self.config)

    def manifest(self) -> Manifest:
        """Its tables; refused with every problem by name."""
        from provisa.codesource.manifest import PYTHON_RULES, read_manifest

        return read_manifest(self.declarations(), PYTHON_RULES)

    def operations(self) -> dict:
        return operations(self.config)

    def read_context(self, export: str, context: dict | None) -> dict:
        """The read context the worker is given: ``context`` with its compiled query."""
        query = compiled_read(self.config, export, context)
        assert context is not None  # compiled_read refuses a read with none
        return {**context, "query": query}

    def host_command(self, directory: Path, manifest: Manifest) -> HostCommand:
        """How Provisa's Rust worker serves the code ``directory`` holds, each read's query
        compiled here."""
        import dataclasses

        from provisa.codesource.connectors import connector_command

        command = connector_command(directory, self.operations(), manifest)
        return dataclasses.replace(command, reads=self.read_context)
