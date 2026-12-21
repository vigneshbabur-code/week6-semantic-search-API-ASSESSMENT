import time
import uuid
import numpy as np
import faiss
from qdrant_client import QdrantClient, models
from pathlib import Path

QDRANT_DIR = Path(__file__).resolve().parents[1] / "data" / "qdrant_store"
COLLECTION = "assessment_docs"
NS = uuid.UUID("9a8b7c6d-5e4f-3a2b-1c0d-9e8f7a6b5c4d")


def faiss_benchmark(n: int = 50000, dim: int = 128) -> None:
    rng = np.random.default_rng(123)
    xb = rng.random((n, dim), dtype=np.float32)
    xq = rng.random((20, dim), dtype=np.float32)

    exact = faiss.IndexFlatL2(dim)
    exact.add(xb)
    t0 = time.perf_counter()
    _, gt_idx = exact.search(xq, 10)
    exact_ms = (time.perf_counter() - t0) * 1000

    hnsw = faiss.IndexHNSWFlat(dim, 32)
    hnsw.hnsw.efSearch = 64
    hnsw.add(xb)
    t0 = time.perf_counter()
    _, ann_idx = hnsw.search(xq, 10)
    hnsw_ms = (time.perf_counter() - t0) * 1000

    recalls = [len(set(gt_idx[i]) & set(ann_idx[i])) / 10.0 for i in range(len(xq))]
    print(f"Exact: {exact_ms:.1f} ms | HNSW: {hnsw_ms:.1f} ms | recall@10: {np.mean(recalls):.2f}")


def qdrant_demo() -> None:
    client = QdrantClient(path=str(QDRANT_DIR))
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
    )
    print("Qdrant index status (before upsert):", client.get_collection(COLLECTION).status)

    rng = np.random.default_rng(7)
    points = []
    for src, doc_type, pages in [("a.pdf", "PDF", [1, 2, 3, 4]), ("b.docx", "DOCX", [1, 3])]:
        for p in pages:
            vec = rng.normal(size=384).astype(np.float32)
            vec /= np.linalg.norm(vec)
            pid = str(uuid.uuid5(NS, f"{src}:{p}"))
            points.append(models.PointStruct(id=pid, vector=vec.tolist(), payload={"source": src, "doc_type": doc_type, "page": p}))

    client.upsert(collection_name=COLLECTION, points=points, wait=True)
    count_run1 = client.count(COLLECTION, exact=True).count
    client.upsert(collection_name=COLLECTION, points=points, wait=True)
    count_run2 = client.count(COLLECTION, exact=True).count
    print(f"Upsert count check -> Run 1: {count_run1} | Run 2: {count_run2}")

    flt = models.Filter(
        must=[
            models.FieldCondition(key="doc_type", match=models.MatchValue(value="PDF")),
            models.FieldCondition(key="page", range=models.Range(gte=3)),
        ]
    )
    res = client.query_points(collection_name=COLLECTION, query=points[0].vector, query_filter=flt, limit=5)
    print(f"Filtered search (doc_type=PDF, page>=3): {len(res.points)} results")

    client.delete(
        collection_name=COLLECTION,
        points_selector=models.FilterSelector(filter=models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value="b.docx"))])),
        wait=True,
    )
    print("Count after deleting b.docx:", client.count(COLLECTION, exact=True).count)

    print("\n| Aspect | pgvector | Qdrant |")
    print("|---|---|---|")
    print("| Setup | PostgreSQL extension | Standalone/Docker or local client |")
    print("| Filtering | SQL WHERE + indexes | Native payload filters |")
    print("| Scale | Good up to millions with tuning | Built for dedicated ANN scale |")
    print("| When to choose | Existing relational joins | Dedicated vector search + payloads |")


def main() -> None:
    print("ANN finds near neighbors fast; HNSW builds multi-layer proximity graphs for sub-linear lookup.")
    faiss_benchmark()
    qdrant_demo()


if __name__ == "__main__":
    main()