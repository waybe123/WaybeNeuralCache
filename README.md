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

## Offline LLM experiment

[Measured separately](benchmarks/llm.json) with the installed 1.0.0 wheel, 128 sequential requests, 16 ticket contexts, greedy generation up to eight new tokens, RTX 3060 Laptop FP16, CPU MiniLM, threshold 0.82, one warm-up. The provider callable records a synthetic intent label alongside actual generated text. The label is used only for evaluation. Different text alone does not imply an error.

Mode | Seconds | Model calls | Wrong intent / semantic hits | Text changed vs uncached
---|---:|---:|---:|---:
Off | 63.46 | 128 | — | 0
Exact | 42.44 | 96 | — | 0
Semantic | 45.72 | 64 | 32/64 | 48
Both | 40.49 | 64 | 32/48 | 48

Use exact matching for this workload. A wrong cached username/password intent recurs on subsequent matching requests. These repeated templates test reuse, not model answer quality.

To reproduce from main, install the semantic extra, CUDA PyTorch 2.9.1 and transformers 4.57.6. Run `python benchmarks/local_llm.py SMOL_DIR MINILM_DIR` with local [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) files and the MiniLM directory described in the API guide. Weights are excluded from distribution.
