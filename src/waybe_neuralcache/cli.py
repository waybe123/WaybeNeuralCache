import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import NeuralCache, SQLite
from .providers import MiniLM


def benchmark(directory: str | None = None) -> list:
    encoder = MiniLM(directory) if directory else None
    results = []
    for mode in ["off", "exact"] + (["semantic", "both"] if encoder else []):
        caches = [
            NeuralCache(
                namespace=s,
                embed=encoder if mode in ("both", "semantic") else None,
                embedding_id="minilm-v2",
                threshold=0.82,
                exact=mode != "semantic",
            )
            for s in ("a", "b")
        ]
        calls = []
        wrong = 0

        def ask(i):
            j, k = divmod(i, 10)
            ns = int(k == 8)
            r = dict(
                model="mock",
                system="brief" if k == 6 else "plain",
                temperature=0.2 if k == 7 else 0,
                prompt=[
                    "How do I reset my password?",
                    "How do I reset my password?",
                    "How can I change my password?",
                    "How do I reset my username?",
                    "Reset password in 10 days",
                    "Reset password in 11 days",
                    "How do I reset my password?",
                    "How do I reset my password?",
                    "How do I reset my password?",
                    "How do I not reset my password?",
                ][k],
                context=j,
            )
            label = [j, ns, 0 if k < 3 else k]

            def mock(_):
                calls.append(i)
                time.sleep(0.003)
                return label

            return (
                mock(r) if mode == "off" else caches[ns].get_or_compute(r, mock)
            ) != label

        start = time.perf_counter()
        wrong = sum(map(ask, range(120)))
        barrier = threading.Barrier(8)

        def burst(_):
            barrier.wait()
            return ask(120)

        with ThreadPoolExecutor(8) as pool:
            wrong += sum(pool.map(burst, range(8)))
        elapsed = time.perf_counter() - start

        def count(key):
            return sum(c.stats().get(key, 0) for c in caches)

        n = sum(count(x) for x in ("exact", "semantic", "miss"))
        results.append(
            dict(
                mode=mode,
                seconds=elapsed,
                calls=len(calls),
                avoided=128 - len(calls),
                exact=count("exact"),
                semantic=count("semantic"),
                miss=count("miss"),
                merged=count("deduplicated"),
                hit_rate=(count("exact") + count("semantic")) / n if n else None,
                false_hits=wrong,
                false_rate=wrong / count("semantic") if count("semantic") else None,
                lookup_ms=count("lookup_ms") / n if n else None,
            )
        )
        for c in caches:
            c.close()
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--version", action="version", version="1.0.0")
    p.add_argument("command", choices=["stats", "inspect", "clear", "benchmark"])
    p.add_argument("--path", default="neural.db")
    p.add_argument("--namespace", default="default")
    p.add_argument("--user", default="default")
    p.add_argument("--model-dir")
    p.add_argument("--yes", action="store_true")
    a = p.parse_args()
    if a.command == "benchmark":
        result = benchmark(a.model_dir)
    else:
        if a.command == "clear" and not a.yes:
            p.error("clear requires --yes")
        c = NeuralCache(SQLite(a.path), namespace=a.namespace, user=a.user)
        result = c.clear() if a.command == "clear" else c.stats()
        if a.command == "inspect":
            result.update(schema=1, path=a.path)
        c.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
