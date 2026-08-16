from fastapi import FastAPI, Depends, HTTPException, status
from pydantic import BaseModel
from typing import List, Dict, Any
from sqlalchemy.orm import Session
from openai import OpenAI

from database import SessionLocal, init_db, ParentDocument, ChildVectorSummary, settings

app = FastAPI(
    title="Multimodal Parent-Child Relational RAG Pipeline",
    description="Implements structure-aware multi-vector RAG mapping vector metrics directly to source layouts."
)

# Initialize OpenAI Client using verified configuration keys
openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)

@app.on_event("startup")
def startup_event():
    init_db()

# DB Dependency injection wrapper
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Pydantic Schemas for Request/Response validation layers
class IngestElement(BaseModel):
    id: str
    content_type: str              # 'text' | 'table' | 'image'
    raw_content: str               # The actual markdown table code, text block, or visual metadata asset
    summary_text: str              # Generated summary string passed into our text embedding model
    metadata_json: Dict[str, Any] = {}

class QueryRequest(BaseModel):
    query: str
    top_k: int = 3

@app.post("/ingest", status_code=status.HTTP_201_CREATED)
async def ingest_document_elements(elements: List[IngestElement], db: Session = Depends(get_db)):
    """
    Accepts structured outputs from layout-aware document parsers.
    Generates summary vector indexes while preserving raw component assets.
    """
    try:
        for elem in elements:
            # 1. Compute summary vectors
            emb_res = openai_client.embeddings.create(
                input=[elem.summary_text],
                model="text-embedding-3-small"
            )
            vector_data = emb_res.data[0].embedding
            
            # 2. Store or update the raw parent node reference asset
            parent_doc = ParentDocument(
                id=elem.id,
                content_type=elem.content_type,
                raw_content=elem.raw_content,
                metadata_json=str(elem.metadata_json)
            )
            db.merge(parent_doc) 
            
            # 3. Create the child vector search record pointing to parent doc store
            child_summary = ChildVectorSummary(
                parent_id=elem.id,
                summary_text=elem.summary_text,
                embedding=vector_data
            )
            db.add(child_summary)
            
        db.commit()
        return {"status": "success", "message": f"Successfully indexed {len(elements)} structural elements."}
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

@app.post("/query")
async def query_multimodal_rag(request: QueryRequest, db: Session = Depends(get_db)):
    """
    Executes a vector search over structural summaries and resolves results
    back to their original high-fidelity layout states for LLM evaluation.
    """
    try:
        # 1. Convert user search string into vector coordinates
        query_emb_res = openai_client.embeddings.create(
            input=[request.query],
            model="text-embedding-3-small"
        )
        query_vector = query_emb_res.data[0].embedding

        # 2. Execute pgvector Cosine Distance (<=>) optimization retrieval
        results = db.query(ChildVectorSummary).order_by(
            ChildVectorSummary.embedding.cosine_distance(query_vector)
        ).limit(request.top_k).all()

        if not results:
            return {"answer": "No relevant document fragments could be matched.", "sources": []}

        # 3. Map vectors back to original high-fidelity content structures
        retrieved_context = []
        for match in results:
            parent = match.parent
            retrieved_context.append({
                "element_id": parent.id,
                "content_type": parent.content_type,
                "summary_matched": match.summary_text,
                "raw_content": parent.raw_content
            })

        # 4. Inject parent context directly into your LLM generation prompt context layout
        prompt_context = "\n\n".join([
            f"--- [Element ID: {c['element_id']} | Type: {c['content_type']}] ---\n{c['raw_content']}" 
            for c in retrieved_context
        ])
        
        system_instructions = (
            "You are an expert multimodal document system engine. You are provided with precise layout elements "
            "(including pristine markdown table string fragments) extracted via structure-aware parsing tools. "
            "Use this raw parent context to answer the inquiry cleanly. If analytical operations are requested on data tables, "
            "verify row cross-sections precisely."
        )
        
        completion = openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": system_instructions},
                {"role": "user", "content": f"Context:\n{prompt_context}\n\nQuestion: {request.query}"}
            ]
        )

        return {
            "answer": completion.choices[0].message.content,
            "sources": [
                {"id": c["element_id"], "type": c["content_type"], "summary_index_match": c["summary_matched"]} 
                for c in retrieved_context
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
