"""Optional local CPU benchmark helper. Only tool descriptions and public probes on stdin."""

import hashlib
import json
import statistics
import sys
import time

import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def main():
    raw = sys.stdin.buffer.read()
    docs, queries = json.loads(raw)
    torch.set_num_threads(2)
    kwargs = dict(local_files_only=True, revision=REVISION, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **kwargs)
    model = AutoModel.from_pretrained(MODEL, use_safetensors=True, **kwargs).eval()

    @torch.inference_mode()
    def embed(texts):
        inp = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
        states = model(**inp).last_hidden_state
        mask = inp["attention_mask"].unsqueeze(-1)
        return torch.nn.functional.normalize((states * mask).sum(1) / mask.sum(1), dim=1)

    index = torch.cat([embed(docs[i : i + 8]) for i in range(0, len(docs), 8)])
    scores = []
    delays = []
    for text in queries:
        start = time.perf_counter_ns()
        scores.append((embed([text]) @ index.T)[0].tolist())
        delays.append((time.perf_counter_ns() - start) / 1000)
    print("median query microseconds", statistics.median(delays), file=sys.stderr)
    print(
        json.dumps(
            {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "model": MODEL,
                "revision": REVISION,
                "scores": scores,
            }
        )
    )


if __name__ == "__main__":
    main()
