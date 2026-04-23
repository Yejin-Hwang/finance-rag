import faiss
import numpy as np

def build_index(embeddings: np.ndarray) -> faiss.Index:
    dim = embeddings.shape[1]  # 384
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype(np.float32))
    print(f"FAISS index built — {index.ntotal} vectors")
    return index

def retrieve(query: str, chunks: list, index: faiss.Index, embedder, top_k: int = 3) -> list:
    query_vec = embedder.encode([query]).astype(np.float32)
    distances, indices = index.search(query_vec, top_k)
    results = []
    for i, idx in enumerate(indices[0]):
        results.append({
            "rank": i + 1,
            "source": chunks[idx]["source"],
            "text": chunks[idx]["text"],
            "distance": distances[0][i]
        })
    return results