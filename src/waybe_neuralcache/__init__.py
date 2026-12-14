"""Local JSON response cache."""

import asyncio
import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from collections import Counter
from concurrent.futures import Future
from contextlib import contextmanager
from typing import Any, Callable, ContextManager, Protocol

log = logging.getLogger(__name__)


def canonical(x: Any) -> str:
    if isinstance(x, dict):
        if not all(isinstance(k, str) for k in x):
            raise TypeError("JSON object keys must be strings")
        for value in x.values():
            canonical(value)
    elif isinstance(x, list):
        for value in x:
            canonical(value)
    elif not isinstance(x, (str, int, float, bool, type(None))):
        raise TypeError("JSON values required")
    return json.dumps(
        x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def digest(x: Any) -> str:
    return hashlib.sha256(canonical(x).encode()).hexdigest()


class Backend(Protocol):
    def transaction(self) -> ContextManager[sqlite3.Connection]: ...
    def close(self) -> None: ...


class SQLite:
    def __init__(self, path: str = ":memory:"):
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(path, timeout=15, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        with self.transaction() as db:
            if db.execute("PRAGMA user_version").fetchone()[0] not in (0, 1):
                raise ValueError("unknown cache schema")
            db.execute(
                "CREATE TABLE IF NOT EXISTS responses(k TEXT PRIMARY KEY, ns TEXT, owner TEXT, model TEXT, bucket TEXT, vector TEXT, answer TEXT, expiry REAL, touched INTEGER, hits INTEGER, size INTEGER)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS candidates ON responses(bucket)")
            db.execute("PRAGMA user_version=1")

    @contextmanager
    def transaction(self):
        with self.lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            yield self.conn

    def close(self) -> None:
        with self.lock:
            self.conn.close()


def guarded(text: str) -> list[str]:
    return re.findall(
        r"\d+(?:[.,:/-]\d+)*|[-+%<>]|\b(?:not|no|never|without|cannot|none|except|before|after|today|tomorrow|yesterday|monday|tuesday|wednesday|thursday|friday|saturday|sunday|jan\w*|feb\w*|mar\w*|apr\w*|may|jun\w*|jul\w*|aug\w*|sep\w*|oct\w*|nov\w*|dec\w*|değil|yok)\b|n['’]t\b",
        text.casefold(),
    )


class NeuralCache:
    def __init__(
        self,
        backend: str | Backend = "memory",
        *,
        path: str = "neural.db",
        ttl: float = 3600,
        max_entries: int = 10000,
        max_bytes: int = 64 << 20,
        policy: str = "lru",
        namespace: str = "default",
        user: str = "default",
        embed: Callable | None = None,
        embedding_id: str = "",
        threshold: float = 0.94,
        top_k: int = 5,
        exact: bool = True,
        sensitive: tuple[str, ...] = (
            "password",
            "authorization",
            "api_key",
            "secret",
            "access_token",
        ),
        unit_cost: float | None = None,
    ):
        if (
            policy not in ("lru", "lfu")
            or min(ttl, max_entries, max_bytes, top_k) <= 0
            or not 0 <= threshold <= 1
        ):
            raise ValueError("invalid cache policy")
        if embed and not embedding_id:
            raise ValueError("provide a versioned embedding_id")
        if isinstance(backend, str):
            if backend not in ("memory", "sqlite"):
                raise ValueError("unknown backend")
            backend = SQLite(path if backend == "sqlite" else ":memory:")
        self.store = backend
        self.ttl, self.limit, self.capacity, self.policy = (
            ttl,
            max_entries,
            max_bytes,
            policy,
        )
        self.namespace, self.user = namespace, user
        self.embed, self.embedding_id, self.threshold, self.top_k, self.exact = (
            embed,
            embedding_id,
            threshold,
            top_k,
            exact,
        )
        self.sensitive = {s.lower() for s in sensitive}
        self.cost = unit_cost
        self.count = Counter()
        self.lock = threading.RLock()
        self.pending = {}
        self.tasks = set()
        self.epoch = 0

    def _add(self, key, n=1):
        with self.lock:
            self.count[key] += n

    def _skip(self, x):
        if isinstance(x, list):
            return any(map(self._skip, x))
        if isinstance(x, dict):
            return any(
                k.lower() in self.sensitive
                or (
                    k.lower()
                    in {
                        "tool",
                        "tools",
                        "tool_calls",
                        "functions",
                        "function_call",
                        "side_effect",
                        "sensitive",
                        "time_dependent",
                    }
                    and v
                )
                or (k == "cache" and v is False)
                or self._skip(v)
                for k, v in x.items()
            )
        return False

    def key(self, request: dict) -> str:
        if not request.get("model"):
            raise ValueError("model required")
        return digest([self.namespace, self.user, request])

    def _semantic(self, r):
        if not self.embed:
            return None, None
        ctx = r.copy()
        text = ctx.pop("prompt", None)
        if (
            text is None
            and ctx.get("messages")
            and ctx["messages"][-1].get("role") == "user"
        ):
            last = ctx["messages"][-1].copy()
            text = last.pop("content", None)
            ctx["messages"] = [*ctx["messages"][:-1], last]
        if not isinstance(text, str) or not text:
            return None, None
        import numpy as np

        v = np.asarray(self.embed(text), dtype=float)
        norm = np.linalg.norm(v)
        if v.ndim != 1 or not norm or not np.isfinite(norm):
            raise ValueError("invalid embedding")
        return digest(
            [self.namespace, self.user, self.embedding_id, ctx, guarded(text)]
        ), (v / norm).tolist()

    def _lookup(self, r):
        start = time.perf_counter()
        k = self.key(r)
        row = None
        kind = "miss"
        if not self._skip(r):
            with self.store.transaction() as db:
                if self.exact:
                    row = db.execute(
                        "SELECT k,answer FROM responses WHERE k=? AND expiry>?",
                        (k, time.time()),
                    ).fetchone()
                if row:
                    kind = "exact"
            if not row and self.embed:
                bucket, v = self._semantic(r)
                if bucket:
                    import numpy as np

                    with self.store.transaction() as db:
                        rows = db.execute(
                            "SELECT k,vector FROM responses WHERE bucket=? AND expiry>?",
                            (bucket, time.time()),
                        ).fetchall()
                        if rows:
                            scores = np.asarray([json.loads(x[1]) for x in rows]) @ v
                            for i in scores.argsort()[::-1][: self.top_k]:
                                if scores[i] >= self.threshold:
                                    row = db.execute(
                                        "SELECT k,answer FROM responses WHERE k=?",
                                        (rows[i][0],),
                                    ).fetchone()
                                    kind = "semantic"
                                    break
            if row:
                with self.store.transaction() as db:
                    db.execute(
                        "UPDATE responses SET hits=hits+1,touched=? WHERE k=?",
                        (time.time_ns(), row[0]),
                    )
        self._add(kind)
        self._add("lookup_ms", (time.perf_counter() - start) * 1000)
        log.debug("lookup %s", kind)
        return json.loads(row[1]) if row else None

    def get(self, request: dict) -> Any:
        return self._lookup(request)

    def set(self, request: dict, value: Any) -> bool:
        k = self.key(request)
        if value is None or self._skip(request) or self._skip(value):
            return False
        bucket, v = self._semantic(request)
        fields = (
            k,
            digest(self.namespace),
            digest(self.user),
            digest(request["model"]),
            bucket,
            canonical(v),
            canonical(value),
        )
        size = len(canonical(list(fields)).encode())
        if size > self.capacity:
            return False
        with self.store.transaction() as db:
            db.execute("DELETE FROM responses WHERE expiry<=?", (time.time(),))
            db.execute(
                "INSERT OR REPLACE INTO responses VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (*fields, time.time() + self.ttl, time.time_ns(), 0, size),
            )
            order = "hits,touched" if self.policy == "lfu" else "touched"
            while True:
                n, b = db.execute("SELECT count(*),sum(size) FROM responses").fetchone()
                if n <= self.limit and (b or 0) <= self.capacity:
                    break
                db.execute(
                    "DELETE FROM responses WHERE k=(SELECT k FROM responses WHERE k<>? ORDER BY "
                    + order
                    + " LIMIT 1)",
                    (k,),
                )
                self._add("evictions")
        return True

    def clear(self, model: str | None = None, *, request: dict | None = None) -> int:
        sql = "DELETE FROM responses WHERE ns=? AND owner=?"
        args = [digest(self.namespace), digest(self.user)]
        if model is not None:
            sql += " AND model=?"
            args.append(digest(model))
        if request is not None:
            sql += " AND k=?"
            args.append(self.key(request))
        with self.lock:
            self.epoch += 1
        with self.store.transaction() as db:
            return db.execute(sql, args).rowcount

    def delete(self, request: dict) -> bool:
        return bool(self.clear(request=request))

    def _join(self, r):
        with self.lock:
            key = (self.epoch, self.key(r))
            if key in self.pending:
                self._add("deduplicated")
                return key, self.pending[key], False
            f = self.pending[key] = Future()
            return key, f, True

    def _finish(self, key, f, value=None, error=None):
        with self.lock:
            self.pending.pop(key, None)
        if error is not None:
            f.set_exception(error)
        else:
            f.set_result(value)

    def get_or_compute(self, request: dict, compute_fn: Callable) -> Any:
        start = time.perf_counter()
        try:
            if self._skip(request):
                return compute_fn(request)
            key, f, leader = self._join(request)
            if not leader:
                return f.result()
            try:
                value = self.get(request)
                if value is None:
                    value = compute_fn(request)
                    if self.epoch == key[0]:
                        self.set(request, value)
            except BaseException as e:
                self._finish(key, f, error=e)
                raise
            self._finish(key, f, value)
            return value
        finally:
            self._add("request_ms", (time.perf_counter() - start) * 1000)
            self._add("requests")

    async def aget_or_compute(self, request: dict, compute_fn: Callable) -> Any:
        start = time.perf_counter()
        try:
            if self._skip(request):
                return await compute_fn(request)
            key, f, leader = self._join(request)

            async def run():
                try:
                    value = await asyncio.to_thread(self.get, request)
                    if value is None:
                        value = await compute_fn(request)
                        if self.epoch == key[0]:
                            await asyncio.to_thread(self.set, request, value)
                    self._finish(key, f, value)
                except BaseException as e:
                    self._finish(key, f, error=e)

            if leader:
                task = asyncio.create_task(run())
                self.tasks.add(task)
                task.add_done_callback(self.tasks.discard)
            return await asyncio.shield(asyncio.wrap_future(f))
        finally:
            self._add("request_ms", (time.perf_counter() - start) * 1000)
            self._add("requests")

    def stats(self) -> dict:
        with self.store.transaction() as db:
            n, b = db.execute(
                "SELECT count(*),sum(size) FROM responses WHERE expiry>? AND ns=? AND owner=?",
                (time.time(), digest(self.namespace), digest(self.user)),
            ).fetchone()
        with self.lock:
            c = self.count.copy()
        total = sum(c[x] for x in ("exact", "semantic", "miss")) or 1
        saved = c["exact"] + c["semantic"] + c["deduplicated"]
        return dict(
            c,
            entries=n,
            bytes=b or 0,
            avoided=saved,
            estimated_savings=None if self.cost is None else saved * self.cost,
            mean_lookup_ms=c["lookup_ms"] / total,
            mean_request_ms=c["request_ms"] / max(1, c["requests"]),
            **{x + "_rate": c[x] / total for x in ("exact", "semantic", "miss")},
        )

    def close(self) -> None:
        self.store.close()
