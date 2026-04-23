import json
import os

def save_chunks(chunks: list, path: str = "results/chunks.json"):
    with open(path, "w") as f:
        json.dump(chunks, f, indent=2)
    print(f"Saved {len(chunks)} chunks → {path}")

def load_chunks(path: str = "results/chunks.json") -> list:
    with open(path) as f:
        return json.load(f)

def save_embeddings(embeddings, path: str = "results/embeddings.npy"):
    import numpy as np
    np.save(path, embeddings)
    print(f"Saved embeddings → {path}")

def load_embeddings(path: str = "results/embeddings.npy"):
    import numpy as np
    return np.load(path)