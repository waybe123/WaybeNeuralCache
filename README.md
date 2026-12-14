# WaybeNeuralCache

A lightweight, provider-independent caching SDK for efficient LLM inference, semantic response reuse, and concurrent request deduplication.

## Installation

With Git and Python 3.10+ installed:

```sh
python -m pip install "waybe-neuralcache @ git+https://github.com/waybe123/WaybeNeuralCache.git@v1.0.0"
neuralcache --version
```

Local measurements use CPython 3.12.16 on Windows 11 Pro x64, i7-12700H, 16 GB RAM and RTX 3060 Laptop (6 GiB). Other environments are targets pending CI or independent testing. See [API notes](docs/API.md), [examples](examples) and [dependency terms](THIRD_PARTY.md).


## Quick start

```python
from waybe_neuralcache import NeuralCache
cache = NeuralCache("sqlite", path="demo.db", ttl=3600, user="alice")
request = {"model":"local", "version":"v2", "prompt":"Define entropy", "seed":7}
print(cache.get_or_compute(request, lambda req: "Example response"))
print(cache.stats())
cache.close()
```

```text
JSON + trusted tenant → SHA-256 → single flight → exact → optional cosine
                                    ↓ miss                  ↑
                              callable → SQLite (RAM or WAL file)
```

## Mock experiment

Run `neuralcache benchmark --model-dir PATH` with the two [MiniLM files](docs/API.md). Without weights it runs the first two cases. [Raw data](benchmarks/mock.json) covers 120 labeled prompts and an eight-thread burst, a 3 ms simulated provider and real CPU embeddings. Hits exclude seven coalesced followers. False rate uses semantic hits alone.

Mode | Seconds | Mean lookup ms | Hit % | Calls avoided | False semantic hits
---|---:|---:|---:|---:|---:
Off | 0.397 | — | — | 0 | —
Exact | 0.401 | 0.033 | 9.92 | 19 | —
Semantic | 2.960 | 12.127 | 29.75 | 43 | 12/36
Both | 2.919 | 11.494 | 29.75 | 43 | 12/24

**Unsafe matches occurred** at the experimental 0.82 threshold across repeated password/username scenarios. Embedding overhead exceeded the mock latency. These are controlled labels with repeated templates, not production accuracy or real LLM timing. Semantic reuse is off by default. Validate on your own domain before enabling it.
