import gc
import json
import threading
import time
import resource
import numpy as np
from types import SimpleNamespace


def test_probe(capsys):
    from provisa.graph_analytics import catalog, algorithms

    stop = False
    state = {"gap": 0.0}

    def tick():
        last = time.perf_counter()
        while not stop:
            time.sleep(0.005)
            now = time.perf_counter()
            state["gap"] = max(state["gap"], now - last)
            last = now

    threading.Thread(target=tick, daemon=True).start()
    pauses = []
    t = {}

    def cb(phase, info):
        if phase == "start":
            t["s"] = time.perf_counter()
        else:
            pauses.append((time.perf_counter() - t["s"], info["generation"]))

    gc.callbacks.append(cb)
    out = []

    def run(name, f):
        time.sleep(0.05)
        state["gap"] = 0
        pauses.clear()
        s = time.perf_counter()
        r = f()
        e = time.perf_counter() - s
        time.sleep(0.03)
        out.append(
            f"{name:28s} took {e:7.2f}s  longest GIL hold {state['gap']:6.2f}s  longest gc {max([p[0] for p in pauses], default=0):6.2f}s n2={sum(p[1] == 2 for p in pauses)}"
        )
        return r

    N, M = 300_000, 3_000_000
    rng = np.random.default_rng(1)
    s = rng.integers(0, N, M).tolist()
    d = rng.integers(0, N, M).tolist()
    import networkx as nx
    import zlib

    def build():
        g = nx.MultiDiGraph()
        g.add_nodes_from((n, {"labels": ("Person",), "properties": {}}) for n in range(N))
        g.add_edges_from((a, b, {"type": "KNOWS"}) for a, b in zip(s, d))
        return g

    g = run("build graph", build)
    data = run("_packed", lambda: catalog._packed(g))
    raw = run("zlib.decompress", lambda: zlib.decompress(data))
    held = run("json.loads", lambda: json.loads(raw))
    run("json.dumps", lambda: json.dumps(held))

    def drop():
        nonlocal held
        held = None

    run("free the json lists", drop)

    def dropg():
        nonlocal g
        g = None

    run("free the graph", dropg)
    g = run("_unpacked", lambda: catalog._unpacked(data))
    p = SimpleNamespace(graph=g, orientations={"KNOWS": "NATURAL"})
    sub = run("subgraph", lambda: algorithms.subgraph(p, "x", ["*"], ["*"]))
    r = run("page_rank", lambda: algorithms.page_rank(sub, 0.85, 20, 1e-7))
    run("distribution", lambda: algorithms.distribution(list(r.scores.values()), (50, 90, 99)))
    run("wcc", lambda: algorithms.weakly_connected_components(sub, False))
    a = nx.to_scipy_sparse_array(sub, dtype=float, format="csr")
    from scipy.sparse import csgraph

    run("dijkstra 128 rows", lambda: csgraph.dijkstra(a, unweighted=True, indices=np.arange(128)))
    rows = [{"nodeId": i, "score": float(i)} for i in range(3_000_000)]
    run("json.dumps 3M rows", lambda: json.dumps(rows))
    rnd = [str(x) for x in s]
    run("sorted 3M str", lambda: sorted(rnd))
    out.append(f"rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    import warnings

    warnings.warn("PROBE\n" + "\n".join(out))
