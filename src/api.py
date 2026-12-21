import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from src.task2_chunking_metadata import fixed_token_chunks, make_chunk_id

API_KEY = os.getenv("SEARCH_API_KEY", "dev-secret-key")
DEFAULT_QDRANT_PATH = Path(__file__).resolve().parents[1] / "data" / "qdrant_store"
COLLECTION = "api_docs"
MODEL_NAME = "all-MiniLM-L6-v2"


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=20)
    doc_type: str | None = None
    min_score: float | None = Field(None, ge=-1.0, le=1.0)


def verify_api_key(x_api_key: str = Header(...)) -> None:
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    qdrant_path = Path(os.getenv("QDRANT_PATH", str(DEFAULT_QDRANT_PATH)))
    qdrant_path.mkdir(parents=True, exist_ok=True)

    app.state.model = SentenceTransformer(MODEL_NAME)
    client = QdrantClient(path=str(qdrant_path))
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
        )
    app.state.qdrant = client
    try:
        yield
    finally:
        client.close()


app = FastAPI(title="Semantic Document Search API", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/documents", dependencies=[Depends(verify_api_key)])
async def upload_document(file: UploadFile = File(...), doc_type: str = "TXT") -> dict:
    raw = await file.read()
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Uploaded document is empty")

    chunks = fixed_token_chunks(text, size=256, overlap=32)
    vecs = app.state.model.encode(chunks, normalize_embeddings=True)
    points = []
    for i, (chunk, vec) in enumerate(zip(chunks, vecs)):
        pid = make_chunk_id(file.filename or str(uuid.uuid4()), 1, i)
        points.append(
            models.PointStruct(
                id=pid,
                vector=vec.tolist(),
                payload={
                    "source": file.filename,
                    "page": 1,
                    "section": "Uploaded",
                    "doc_type": doc_type,
                    "text": chunk,
                },
            )
        )
    app.state.qdrant.upsert(collection_name=COLLECTION, points=points, wait=True)
    return {"filename": file.filename, "indexed_chunks": len(points)}


@app.post("/search", dependencies=[Depends(verify_api_key)])
def search(req: SearchRequest) -> dict:
    q_vec = app.state.model.encode([req.query], normalize_embeddings=True)[0].tolist()
    q_filter = None
    if req.doc_type:
        q_filter = models.Filter(
            must=[models.FieldCondition(key="doc_type", match=models.MatchValue(value=req.doc_type))]
        )
    res = app.state.qdrant.query_points(
        collection_name=COLLECTION,
        query=q_vec,
        query_filter=q_filter,
        limit=req.top_k,
        score_threshold=req.min_score,
        with_payload=True,
    )
    hits = []
    for pt in res.points:
        p = pt.payload or {}
        hits.append(
            {
                "source": p.get("source"),
                "page": p.get("page"),
                "section": p.get("section"),
                "doc_type": p.get("doc_type"),
                "score": round(float(pt.score), 4),
                "text": p.get("text"),
            }
        )
    return {"results": hits}