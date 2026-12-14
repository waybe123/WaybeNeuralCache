from pathlib import Path

import httpx


def local(request: dict, provider: str = "openai", port: int | None = None) -> dict:
    """POST to loopback only. Supply messages in the provider's format."""
    if provider not in ("openai", "llama.cpp", "ollama"):
        raise ValueError(provider)
    ollama = provider == "ollama"
    url = f"http://127.0.0.1:{port or (11434 if ollama else 8080)}" + (
        "/api/chat" if ollama else "/v1/chat/completions"
    )
    with httpx.Client(timeout=120, trust_env=False) as client:
        return (
            client.post(url, json={**request, "stream": False})
            .raise_for_status()
            .json()
        )


class MiniLM:
    """Local all-MiniLM-L6-v2 ONNX encoder."""

    def __init__(self, directory: str):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root = Path(directory)
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.model = ort.InferenceSession(
            str(root / "model_quint8_avx2.onnx"), providers=["CPUExecutionProvider"]
        )

    def __call__(self, text: str):
        import numpy as np

        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        if ids.size > 256:
            raise ValueError("MiniLM input exceeds 256 tokens")
        return self.model.run(
            None,
            dict(
                input_ids=ids,
                attention_mask=np.ones_like(ids),
                token_type_ids=np.zeros_like(ids),
            ),
        )[0][0].mean(axis=0)
