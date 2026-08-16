import os
import uuid
import json
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, status
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Dict, Any
from sqlalchemy.orm import Session
from openai import OpenAI  # Keep using the OpenAI library
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader 

from database import SessionLocal, init_db, ParentDocument, ChildVectorSummary, settings

# 1. Initialize FastAPI Application Instance with your metadata
app = FastAPI(
    title="Applied AI Prompt API",
    description="API for managing prompts and generating responses using OpenAI-compatible GPT structures over Groq."
)

# 2. Configure the OpenAI client to route to Groq's low-latency server infrastructure
openai_client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=settings.OPENAI_API_KEY  # This variable reads your Groq API key from the .env file
)

# 3. Maintain your lightweight free embedding layer (384 dimensions)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

@app.on_event("startup")
def startup_event():
    init_db()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
class ChatMessage(BaseModel):
    role: str
    content: str

class QueryRequest(BaseModel):
    query: str
    history: List[ChatMessage] = [] 
    top_k: int = 3

@app.get("/")
async def get_frontend():
    return FileResponse("index.html")


@app.post("/upload-pdf")
async def upload_and_process_pdf(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Parses complex layout contents dynamically from input streams.
    Generates semantic search vectors directly from raw page strings.
    """
    try:
        temp_path = f"temp_{uuid.uuid4()}.pdf"
        with open(temp_path, "wb") as f:
            f.write(await file.read())
            
        reader = PdfReader(temp_path)
        real_parsed_elements = []
        
        for idx, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if not page_text or not page_text.strip():
                continue
                
            # Clean up spacing for optimal matching performance
            clean_text = " ".join(page_text.split())
            real_parsed_elements.append({
                "id": f"doc_{uuid.uuid4().hex[:6]}_p{idx+1}",
                "type": "text",
                "raw": clean_text,
                "summary": clean_text  # OPTIMIZATION: Embed the real text content directly!
            })
            
        for element in real_parsed_elements:
            # Calculate vectors directly over the true text payload
            vector_coordinates = embedding_model.encode(element["summary"]).tolist()
            
            parent_doc = ParentDocument(
                id=element["id"],
                content_type=element["type"],
                raw_content=element["raw"],
                metadata_json=json.dumps({"source_file": file.filename})
            )
            db.merge(parent_doc)
            
            child_summary = ChildVectorSummary(
                parent_id=element["id"],
                summary_text=element["summary"][:500],  # Keep structural logging index concise
                embedding=vector_coordinates
            )
            db.add(child_summary)
            
        db.commit()
         
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        return {"status": "success", "elements_count": len(real_parsed_elements)}
        
    except Exception as e:
        db.rollback()
        if 'temp_path' in locals() and os.path.exists(temp_path):
            os.remove(temp_path)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query_multimodal_rag(request: QueryRequest, db: Session = Depends(get_db)):
    try:
        # Router guard for casual greetings
        casual_greetings = ["hey", "hi", "hello", "yo", "good morning", "good afternoon"]
        if request.query.strip().lower() in casual_greetings:
            completion = openai_client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant managing an enterprise RAG pipeline. Greet the user politely."},
                    {"role": "user", "content": request.query}
                ]
            )
            return {"answer": completion.choices[0].message.content, "sources": []}

        # 🧠 CONTEXT CONDENSING STEP
        # If chat history exists, rewrite the query to make it standalone
        search_query = request.query
        if request.history:
            history_context = "\n".join([f"{m.role}: {m.content}" for m in request.history[-4:]]) # Look at last 4 lines
            condense_prompt = (
                f"Given the following conversation history and a follow-up question, rewrite the follow-up question "
                f"to be a standalone query that can be used for semantic vector search. Do NOT answer the question, just rewrite it.\n\n"
                f"Chat History:\n{history_context}\n\nFollow-up Question: {request.query}\n\nStandalone Question:"
            )
            condense_res = openai_client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[{"role": "user", "content": condense_prompt}]
            )
            search_query = condense_res.choices[0].message.content

        # 1. Convert the CONDENSED query into vector arrays
        query_vector = embedding_model.encode(search_query).tolist()
        
        # 2. Execute pgvector search using the rewritten query coordinates
        results = db.query(ChildVectorSummary).order_by(
            ChildVectorSummary.embedding.cosine_distance(query_vector)
        ).limit(request.top_k).all()

        if not results:
            return {"answer": "No relevant document fragments found inside database.", "sources": []}

        retrieved_context = []
        for match in results:
            parent = match.parent
            retrieved_context.append({
                "id": parent.id, "type": parent.content_type, "summary": match.summary_text, "raw": parent.raw_content
            })

        prompt_context = "\n\n".join([f"--- [Element ID: {c['id']} | Type: {c['type']}] ---\n{c['raw']}" for c in retrieved_context])
        
        # 3. Form full conversation history array to hand over to Groq for the final answer
        system_instructions = (
            "You are an enterprise multimodal RAG intelligence agent. Synthesize answers based explicitly on "
            "this verified parental context data. Maintain the tone of the ongoing conversation history logs."
        )
        
        llm_messages = [{"role": "system", "content": system_instructions}]
        # Append historical context records
        for msg in request.history[-4:]:
            llm_messages.append({"role": msg.role, "content": msg.content})
        # Append latest payload context
        llm_messages.append({"role": "user", "content": f"Context Metrics:\n{prompt_context}\n\nUser Inquiry: {request.query}"})

        completion = openai_client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=llm_messages
        )

        return {
            "answer": completion.choices[0].message.content,
            "sources": retrieved_context
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
