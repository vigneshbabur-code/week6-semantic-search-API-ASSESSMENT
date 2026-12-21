import os
import time
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

SENTENCES = [
    "Employees accrue 18 annual leave days per year.",
    "Paid time off balances reset at the start of January.",
    "Incident responders must acknowledge P1 alerts in 15 minutes.",
    "Critical outages require rapid on-call escalation.",
    "Database backups run nightly to encrypted object storage.",
    "PostgreSQL snapshots protect against accidental table drops.",
    "Rate limiting prevents API clients from flooding endpoints.",
    "Token bucket throttles protect gateway throughput.",
    "Quarterly audits verify SOC2 access controls.",
    "Compliance reviews check least-privilege permissions.",
]


def cosine_similarity(a, b) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def embed_with_api(texts: list[str]) -> tuple[np.ndarray, float, str]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        t0 = time.perf_counter()
        rng = np.random.default_rng(42)
        vecs = rng.normal(size=(len(texts), 384)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs, time.perf_counter() - t0, "mock-api-fallback (no OPENAI_API_KEY)"

    import urllib.request
    import json

    t0 = time.perf_counter()
    req = urllib.request.Request(
        "https://api.openai.com/v1/embeddings",
        data=json.dumps({"model": "text-embedding-3-small", "input": texts}).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    vecs = np.array([row["embedding"] for row in payload["data"]], dtype=np.float32)
    return vecs, time.perf_counter() - t0, "text-embedding-3-small"


def main() -> None:
    print("Vector checks:")
    print("[1,2,3] vs [2,4,6] ->", round(cosine_similarity([1, 2, 3], [2, 4, 6]), 4))
    print("[1,0] vs [0,1] ->", round(cosine_similarity([1, 0], [0, 1]), 4))
    print("[1,0] vs [-1,0] ->", round(cosine_similarity([1, 0], [-1, 0]), 4))

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")
    t0 = time.perf_counter()
    local_vecs = model.encode(SENTENCES, normalize_embeddings=True)
    local_time = time.perf_counter() - t0

    api_vecs, api_time, api_label = embed_with_api(SENTENCES)
    print(f"Local dim: {local_vecs.shape[1]} ({local_time:.3f}s) | API ({api_label}) dim: {api_vecs.shape[1]} ({api_time:.3f}s)")

    sim_matrix = sk_cosine(local_vecs)
    print("Similarity matrix shape:", sim_matrix.shape)
    print("Sklearn vs custom check:", round(cosine_similarity(local_vecs[0], local_vecs[1]), 4), round(float(sim_matrix[0, 1]), 4))

    pairs = []
    for i in range(len(SENTENCES)):
        for j in range(i + 1, len(SENTENCES)):
            words_i = set(SENTENCES[i].lower().split())
            words_j = set(SENTENCES[j].lower().split())
            overlap = len(words_i & words_j)
            pairs.append((float(sim_matrix[i, j]), overlap, i, j))
    pairs.sort(reverse=True)

    print("Top 3 similar pairs:")
    for score, ov, i, j in pairs[:3]:
        print(f"  {score:.4f} (shared_words={ov}): '{SENTENCES[i]}' <-> '{SENTENCES[j]}'")

    low_overlap = [p for p in pairs if p[1] == 0]
    if low_overlap:
        score, _, i, j = low_overlap[0]
        print(f"High similarity, zero shared words ({score:.4f}): '{SENTENCES[i]}' <-> '{SENTENCES[j]}'")

    # 1. Semantic search (3 queries)
    queries = ["vacation days", "server outage", "access audit"]
    q_vecs = model.encode(queries, normalize_embeddings=True)
    scores = sk_cosine(q_vecs, local_vecs)
    for q, row in zip(queries, scores):
        best = int(np.argmax(row))
        print(f"Search '{q}' -> ({row[best]:.3f}) {SENTENCES[best]}")

    # 2. Duplicate detection
    dup_threshold = 0.72
    dups = [(i, j, round(s, 3)) for s, _, i, j in pairs if s >= dup_threshold]
    print(f"Duplicates (>= {dup_threshold}):", dups)

    # 3. K-Means clustering
    km = KMeans(n_clusters=3, n_init=10, random_state=42)
    labels = km.fit_predict(local_vecs)
    cluster_names = {0: "Operations & Reliability", 1: "Policies & Governance", 2: "Infrastructure & APIs"}
    for cid in range(3):
        items = [SENTENCES[i] for i, lbl in enumerate(labels) if lbl == cid]
        print(f"Cluster {cid} ({cluster_names.get(cid, 'Topic')}): {items}")

    print(
        "Local vs API note:\n"
        "Local models avoid per-token fees, keep sensitive policies on-premise, and work offline.\n"
        "API models remove GPU/RAM maintenance and often offer stronger multilingual accuracy.\n"
        "Pick local for privacy and steady batch volume; pick API for zero-ops bursts."
    )


if __name__ == "__main__":
    main()