# Kept reads over Bolt: design

How a repeated Cypher read over Bolt is answered by the compiled core of [compiled-operations.md](compiled-operations.md), section 8 (REQ-2404), and how every Bolt answer is encoded in Rust (REQ-2194). Nothing here is built. It follows [pgwire-adapter-design.md](pgwire-adapter-design.md) and says only what differs. Dated 2026-12-29, read on main at `bcce1fe41c`.

The evidence tags are that page's: `[code]` read in this tree, `[measured]` run for this page as section 2 says, `[design]` proposed here.

## 1. Recommendation

**Build the small form, on one execute interface that names no engine.** Python keeps the socket, the sign-in and the session. For a kept read it hands the core the RUN message as it came. The core finds the plan, binds, runs and encodes with the GIL released, and gives back a result that PULL and DISCARD take bytes from. Python governs nothing, routes nothing, looks no one up and touches no row.

MEASURED_TABLE

If job 6 finds more than 1 ms of processor time a read at 64 busy connections, job 7 follows: Rust reads the socket itself between Python's messages (section 9). Everything built before it is used unchanged.

## 2. What was measured

MEASURED_TEXT

### What clients send

MEASURED_CLIENTS

No recording from these clients can say how often a customer repeats a read, or how often with other values. They run our scripts. What their traffic does show is which messages surround a read, and that a driver sends parameters apart from the text.

A read whose values are parameters repeats exactly, so it needs nothing from the plan-per-shape work. A value written in the text makes another read of each value, in the core as in the Cypher front. Python finds the translation of the shape for it and binds the value, then governs and routes as for any read `[code]`. The core lifts none, so those reads stay on Python's path until the values are lifted for every front. Drivers and object mappers send parameters. Text typed in a browser or built by a language model carries its values.

## 3. One execute interface

The Bolt front hands a kept statement to `core::source` and does not know what runs it. `Source::statement(run, values, limits, out)` is that call today `[code]`, and `Run` has two arms:

| Arm | Runs | Gives the front |
|---|---|---|
| `Run::Pg` | `ops_pgexec` on a lent connection | libpq results, to the front's `Encoder` |
| `Run::Python`, any `Statements` | a source's Python driver, DuckDB's line, a SQLite file | finished text of the front's own form |

The second arm is the obstacle. Its parts are text already encoded, so each engine needs an encoder for each front. `[design]`:

- **`Statements` gives rows.** A part is `Rows`: libpq's result, an Arrow batch, MySQL's raw result or SQLite's cells. The front's `Writing` takes `Rows`. `Run` becomes one `Arc<dyn Statements>` with `start(values, until)`, `cancel` and `closed`.
- **One reader of cells.** The JSON crate already turns libpq, Arrow and MySQL values into its cell type `P` `[code]`. That reader moves to where both encoders use it, and SQLite's cells join it.
- **One choice of what runs a plan.** GraphQL's `_kept_field` holds it today. It moves to `kept_reads.run_of(plan, state)`, which every front calls.

An engine then needs one `Statements`, and every front has it. A front needs one `Writing`, and it has every engine.

### Fronts by engines, today `[code]`

"Rust" means that no Python runs in a served read. "Line" is a thread of Python's that calls the driver for the adapter. An empty cell is Python's, request and all.

| Front | PostgreSQL source | PostgreSQL engine | SQLite file | MySQL, Oracle, SQL Server source | DuckDB engine | Trino, ClickHouse, the warehouses |
|---|---|---|---|---|---|---|
| GraphQL | Rust | Rust | Rust | Line | Line. DuckDB's call and the encoder are Rust | |
| SQL, Cypher, SPARQL, REST, JSON:API, OData over HTTP | Rust | | | | | |
| pgwire | Python, from a kept plan | | Python, from a kept plan | Python, from a kept plan | | |
| **Bolt, after this design** | **Rust** | **Rust** | | | **Rust** | |
| Flight SQL, gRPC, MCP | | | | | | |

What each empty cell needs `[design]`:

| Cell | Needs |
|---|---|
| Any HTTP front on an engine GraphQL has | The interface above, its `_check_plan` widened to `check_route`, and its answers compared with Python's on that engine |
| SQLite file, on Bolt | The same. `sqliteexec` is there |
| MySQL source, on any front | A `Statements` over `mysqlexec`, whose pool Python calls today |
| Oracle, SQL Server source | A driver in Rust, or the line kept |
| Trino, ClickHouse, the warehouses | An execute part in `rust/ops` for each, and its backend's `keeps` |
| Flight SQL, gRPC, MCP | A front of their own |

**DuckDB without the line.** `rust/duckdb_driver.rs` runs in the DuckDB library Python loaded, and its functions are exported in C `[code]`. The core takes their addresses once and calls them itself: lend, run, read the Arrow stream, interrupt, give back. Four things Python does around that call move with it:

| Python's part today | In the core |
|---|---|
| The catalog gate, held for reading while a result is open | `Pool` gets `pause`, `let_go` and `resume`, as `sqliteexec::File` has. A write that moves an attachment waits for the lent connections |
| A source that is not attached, or a live relation | Not kept. An attachment that goes ends the reads of its source, as `end_sources` does |
| The first description of a statement, for its declared types | Taken when the read is kept |
| A statement in a session's own time zone, or a ClickHouse read over HTTP | Not kept |

## 4. Who owns what

Python's connection thread owns the socket, in all three of its forms (plain, TLS, WebSocket), and the state machine. The core owns a read from the message it is handed until it says "Python's" or gives a result. The result then belongs to the session, which holds it by its `qid`.

What one connection keeps, and what it means for a kept read `[code]`:

| State | Effect |
|---|---|
| User, org, roles, the sign-in's `Standing` | Section 6 |
| The database last named, and what it resolved to | The grant, below |
| The caller's graph session | Served when `graph_session_cache` knows it to hold nothing, as over HTTP. Otherwise Python's |
| Environment | Production is served. Another is Python's |
| Transaction open | None. `BEGIN` and `COMMIT` group nothing, so a read before or after a write in one reads what Python's path reads |
| Results open in a transaction, by `qid` | Each is a result of its own |
| FAILED | RUN and PULL are ignored before the core is asked |
| The protocol version | Given to the encoder |

**The grant** `[design]`. Python resolves a RUN's `db` to an org, an environment, a role and whether the operations domains are in reach. That is work for each RUN today, some of it in the database. The session keeps the outcome by the `db` string, once Python's path has served a RUN under it. A grant is used while `Standing` holds and is dropped with the sign-in: at LOGON, LOGOFF, a renewed sign-in, and `CREATE` or `DROP DATABASE`. Its role is the resolved one, a meta-role included.

The suspension of token access is read from the database on each RUN today. It is a column of `user_org_memberships`, whose changes move the access stamp `[code]`, so `Standing` covers it and the kept path does not ask again.

## 5. A read's way through

1. **RUN.** Python reads the tag and leaves the message packed. It checks `_admitted` and finds the grant. One call hands the core the grant, the message, the time left and a `Stop`.
2. **The core** reads the text, the parameters and the `extra` map. It finds the plan under `Stage::Bolt`, by the text, the shape of the parameters, the role and the reach of the operations domains. It binds, runs, reads the first batch and encodes it.
3. **SUCCESS.** The core gives the field names and any warnings. Python adds `t_first`, the `qid` and the licence notice, and moves the state.
4. **PULL n, DISCARD n.** Python keeps `may_pull`, `_hold_to_reach` and `results_ended`, which are comparisons in memory. Then `result.take(n)` gives the RECORD bytes and whether more is left. Python writes them, with the closing SUCCESS and its bookmark.

The statement runs at RUN, as now, so a failure answers RUN, and the fields are known before the first PULL.

**Parameters.** PackStream says each value's type. Whole numbers, floats, booleans, text, nulls and lists of one of them are bound, where the translation puts them in a comparison. Temporal values, points, bytes and maps stay in the key by value until a test shows the binder and Python's path agree on each.

**Rows left over.** Each result holds one encoded batch with the end of every row, so `take(n)` cuts between rows and `has_more` is known. It asks the source for the next batch when the held one runs out. That is the cursor `cypher-bolt-streams` gives Python's path, with the same limit of one batch ahead. The session holds either kind behind the same `take(n)`. A result keeps its connection to the source while rows are left, as Python's cursor does.

**Transactions, bookmarks, routing, RESET.** `BEGIN`, `COMMIT`, `ROLLBACK`, `ROUTE`, `TELEMETRY`, `LOGON` and `LOGOFF` stay Python's handlers. None reads a table. A bookmark is met when it is given, so `bookmarks` in `extra` changes nothing. RESET, a commit, a rollback and a closed connection drop the session's results. The drop cancels a statement still running and gives its connection back.

### Node and relationship numbers

A node is sent by its registered number. The HTTP front keeps up to 100,000 of each kind in the core and gives up an answer that needs another. A graph client browses nodes it has not seen, so on Bolt that would run many reads twice.

The core instead reads the batch, collects the identities it has no number for, and gives them back with the rows still held. Python registers them in one call, as `node_numbers` and `register_node_ids` do now, and hands the numbers in. The core then encodes. No statement runs twice, and a batch whose numbers are known never enters Python.

### When the core does not serve it

It says "Python's" before the client has been sent anything. Python unpacks the same message and runs `handle_run` as it stands today, with the session untouched. A failure of the source is no such case: the core returns it, and Python words it with `run_failure`, as for its own.

| Always Python's | Why |
|---|---|
| Writes, `CALL`, `SHOW`, `CREATE` and `DROP DATABASE`, metric and command calls, a browser's own probes, a full-text listing | Not one read of the model |
| `tx_metadata` with a `provisa_redirect` entry | Delivered elsewhere |
| `// @provisa cache=true` | The response cache's answer. A later job, as the HTTP front serves it |
| What the Cypher front leaves to Python for its plan, and what `kept_reads.check_deployment` and `check_org` refuse | The same reasons |

Whether a text is one of the first row's is decided once, when it is kept.

**How a read comes to be kept.** Python answers it first. `ObservedStatement.keep_answered` decides as it does for HTTP. Its request-reading half, the host and the headers, is split from its plan half, and Bolt gives the second one the grant. Keeping needs the registry and its tending thread to run where Bolt listens without the HTTP adapter.

## 6. Access, cancel and the deadline

**An access change holds within 5 seconds on an open connection.** `_admitted` calls `Standing.holds()` at every RUN and `may_pull` at every PULL. Both compare in memory the stamps of the platform, the org and the environment, the rules' generation, and the ends of grants and credentials `[code]`. A reading is at most 5 seconds old. When one moved, the sign-in is resolved again, which drops the grants. The core is called after that check in the same message and adds none. A model change ends the plan by its `Epochs`, and a result already open when a role changes is ended by `results_ended`, as now.

What the Cypher front checks on each request, on Bolt:

| Check | On Bolt |
|---|---|
| The caller's standing | `_admitted`, above |
| The plan's versions, and a source opened again | The core, unchanged |
| The age of a replica | The core's `judged`, unchanged. Its warning becomes a notification |
| The graph session holds nothing | The core's `sessions`, by the grant's caller |
| The audit record | Section 8 |

**The deadline** opens at RUN and covers the result until its last row is taken, as now. The core gets what is left, tightened by the role's limit, and cancels the statement at its source.

**Cancel.** Bolt has no cancel message. A driver sends RESET or closes the connection, and Python reads neither while a RUN is in progress. That stays as it is. The core call takes a `Stop`, so nothing in it prevents an interrupting RESET.

## 7. The encoder

`rust/encoders/packstream`, a crate that builds without Python. It encodes every Bolt answer. A read Python runs gives it the same `Rows` through a Python binding, and `packstream.py` keeps only the reading of messages.

The input is the engine's batches as cells (section 3), and for each column what it holds: a value, a node, a relationship, a path, or a list or map of them. `graph.rs` reads those shapes out of a cell today and writes JSON. The reading is split from the writing and both encoders use it.

The output is RECORD messages in chunks of at most 16,384 bytes. A whole batch goes in one buffer, with the end of each row noted. Identities are read from the whole batch first (section 5).

- **Versions.** 5.1, 5.3 and 5.4 have one form. `packstream.py` writes that form to a 4.4 client too `[code]`. In 4.4 a node has three fields, a relationship five, and a date-time counts local seconds under another tag. The encoder takes the version and writes 4.4 its own form. This is the one place where its bytes differ from today's.
- **A whole number past 64 bits** is answered as `bolt-large-int-pack` settles it.
- **Proof.** Every shape and scalar at random, through both encoders, the bytes compared. Then the existing Bolt tests.

## 8. Warnings, audit and metering

**Notifications** are in RUN's SUCCESS. The core gives its warnings with the fields. A cut at the row limit found later goes in the last PULL's SUCCESS, where `cypher-bolt-streams` puts Python's.

**Audit.** The core's `record` queues the record Python would write, under surface `bolt`, with the text as sent. It is queued when the result ends: its last row, a DISCARD, or the session dropping it. The Guaranteed level keeps no read.

**Metering.** Python writes every byte, so `egress.report` counts as now, and the core's `Meter` stays unused.

**Tracing.** The span `bolt.run` stays Python's. The core gives its times.

## 9. The full form, if it is wanted later

A connection does not have to change owner for good. Between two messages Python can lend a plain-TCP socket to Rust, with the grant. Rust reads messages, answers `BEGIN`, a kept RUN, PULL, DISCARD and `COMMIT`, and returns with the first message that is not its own. It checks the same stamps before each. TLS and WebSocket connections keep calling the core from Python, unless their TLS ends in Rust as well.

The core call, the results, the encoder and the kept reads are the small form's, unchanged. New are a reader of messages, the state of a transaction held in a form both sides use, and the stamps readable from Rust.

## 10. The four questions

| Asked on 2026-12-14 | Answer | Section |
|---|---|---|
| CPU and rate of both forms at many connections, the hold on the GIL, a worker's ceiling | MEASURED_Q1 | 1, 2 |
| Which session state rules a read out | A graph session that holds something or is not known to be empty, an environment other than production, a redirect in `tx_metadata`. A transaction that has written does not. Bolt has no temporary tables or session settings of SQL's kind. A result read in parts is served | 4, 5 |
| Whether libpq's values can be copied | Text can, after its PackStream length. Whole numbers, floats and temporal values are binary in PackStream and are converted | 7 |
| Whether the full form reuses the small one's call and encoder | Yes, unchanged | 9 |

## 11. Order of work and estimate

Each job lands by itself on main.

| | Job | Depends on | Size |
|---|---|---|---|
| 1 | **Encoder.** `rust/encoders/packstream` with its Python binding, used for every Bolt answer. Measured alone, before and after, at 1 row and 1,000,000 | `cypher-bolt-streams`, `bolt-large-int-pack` | 1 job |
| 2 | **Execute interface.** `Rows` out of `Statements`, one cell reader, `kept_reads.run_of`. No front behaves otherwise | nothing | 1 job |
| 3 | **The call from a thread.** A loop of the worker's own, a blocking call with `Stop`, a result with `take(n)`. Written for pgwire and Bolt alike. This is `pgwire-core-call`, or takes its place if that has not started | 2 | 1 job |
| 4 | **Keeping and serving**, on PostgreSQL, source and engine. The plan half of `keep_answered`, `Stage::Bolt`, the grant, the short RUN, PULL and DISCARD, unknown numbers handed back. Each read sent by both paths and compared, with a restricted role and one with masks | 1, 3 | 1 job, the largest |
| 5 | **DuckDB.** `Statements` over the exported functions, with the gate. Job 4's comparison on DuckDB. GraphQL leaves the line with it | 2, 4 | 1 job |
| 6 | **Measure and prove.** The table of section 1 on the build, on both engines. Bolt conformance, access withdrawn on an open connection under load, the deadline, a connection closed with rows left | 4, 5 | 1 job |
| 7 | **Rust reads the socket** (section 9), only if job 6 misses the line | 6 | 1 to 2 jobs |

Jobs 1 and 2 can run at once. Job 4 edits the parts of `session.py` that `cypher-bolt-streams` edits, so it starts after that lands. After job 5, SQLite and MySQL for Bolt and the HTTP fronts are jobs of their own, then one for each further engine.

**Jobs 1 to 6 should take three days, and six at most**, counted from the landing of `cypher-bolt-streams`. The basis is the pgwire page's: a front of this kind took one agent about three hours, then a review and several fixes. Job 7 would add one to two days.
