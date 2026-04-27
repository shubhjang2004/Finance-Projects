import os
import json
import re
import uuid
import argparse
import numpy as np
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import PromptTemplate
from langchain_anthropic import ChatAnthropic
import torch
from sentence_transformers import SentenceTransformer

FORM_TYPE_KEYWORDS = {
    "insider trading": ["3", "4", "5"],
    "executive compensation": ["DEF 14A"],
    "earnings": ["8-K", "10-Q"],
    "acquisition": ["8-K"],
    "merger": ["8-K"],
    "revenue": ["10-K", "10-Q"],
    "risk": ["10-K"],
}

ALL_TICKERS = [
    "AAPL","MSFT","GOOG","AMZN","META","NVDA","TSLA","ORCL","ADBE","CRM",
    "INTC","AMD","QCOM","TXN","AVGO","NOW","INTU","SNOW","PLTR","UBER",
    "JPM","BAC","WFC","GS","MS","BLK","V","MA","AXP","C",
    "USB","PNC","TFC","COF","SCHW","ICE","CME","SPGI","MCO","BX",
    "JNJ","UNH","PFE","MRK","ABBV","TMO","ABT","DHR","BMY","AMGN",
    "GILD","REGN","VRTX","ISRG","SYK","BSX","MDT","ELV","HUM","CI",
    "XOM","CVX","COP","EOG","SLB","PSX","VLO","MPC","OXY","PXD",
    "PG","KO","PEP","WMT","HD","MCD","NKE","SBUX","TGT","LOW",
    "BA","CAT","GE","HON","UPS","RTX","LMT","DE","MMM","EMR",
]

PROMPT_TEMPLATE = """You are a senior financial analyst with expertise in SEC filings.
Answer the user's question based on the provided context from SEC filings.

{history}

Instructions:
1. Synthesize information across all provided documents.
2. Cite specific companies, years, and filing types when relevant.
3. If the context is insufficient, say so clearly.
4. Be concise but thorough.

Context from SEC filings:
{context}

Question: {question}

Answer:"""


def parse_args():
    parser = argparse.ArgumentParser(description="SEC Filings QA API")
    parser.add_argument("--chroma_path",       type=str, default="./SEC_ChromaDB",  help="Path to ChromaDB")
    parser.add_argument("--anthropic_api_key", type=str, default="",                help="Anthropic API key")
    parser.add_argument("--host",              type=str, default="0.0.0.0",         help="Host to run on")
    parser.add_argument("--port",              type=int, default=8000,              help="Port to run on")
    parser.add_argument("--device",            type=str, default=None,              help="Device: cpu or cuda. Auto-detects if not set.")
    parser.add_argument("--model",             type=str, default="claude-sonnet-4-20250514", help="Anthropic model to use")
    parser.add_argument("--k",                 type=int, default=8,                 help="Number of chunks to retrieve per query")
    return parser.parse_args()


args = parse_args()

CHROMA_PATH       = args.chroma_path       or os.getenv("CHROMA_PATH", "./SEC_ChromaDB")
ANTHROPIC_API_KEY = args.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY", "")
DEVICE            = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

print(f"Device: {DEVICE}")
print(f"ChromaDB: {CHROMA_PATH}")

raw_model = SentenceTransformer("BAAI/bge-base-en-v1.5", device=DEVICE)


class BGEEmbeddings(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        with torch.no_grad():
            return raw_model.encode(
                texts, normalize_embeddings=True,
                batch_size=128, show_progress_bar=False
            ).tolist()

    def embed_query(self, text: str) -> List[float]:
        with torch.no_grad():
            return raw_model.encode(
                text, normalize_embeddings=True,
                show_progress_bar=False
            ).tolist()


embedding_model = BGEEmbeddings()

print(f"Loading ChromaDB from {CHROMA_PATH}...")
vector_store = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_model)
print(f"Loaded {vector_store._collection.count()} chunks")

llm = ChatAnthropic(
    model=args.model,
    anthropic_api_key=ANTHROPIC_API_KEY,
    temperature=0.1
)

QA_PROMPT = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "question", "history"]
)

sessions: Dict[str, List[Dict]] = {}


def get_session(session_id: str) -> List[Dict]:
    if session_id not in sessions:
        sessions[session_id] = []
    return sessions[session_id]


def format_history(history: List[Dict]) -> str:
    if not history:
        return ""
    lines = []
    for turn in history[-6:]:
        lines.append(f"User: {turn['question']}")
        lines.append(f"Assistant: {turn['answer'][:300]}...")
    return "\n".join(lines)


class QueryMetadata(BaseModel):
    ticker:       List[str] = []
    sector:       List[str] = []
    form_type:    List[str] = []
    year:         List[int] = []
    search_query: str       = ""


def parse_query(question: str) -> QueryMetadata:
    tickers   = re.findall(r'\b(' + '|'.join(ALL_TICKERS) + r')\b', question.upper())
    years     = [int(y) for y in re.findall(r'\b(20\d{2})\b', question)]
    form_type = []
    for keyword, forms in FORM_TYPE_KEYWORDS.items():
        if keyword in question.lower():
            form_type.extend(forms)
    if not form_type:
        form_type = ["10-K"]
    return QueryMetadata(
        ticker=list(set(tickers)),
        year=years,
        form_type=list(set(form_type)),
        search_query=question
    )


def build_filter(meta: QueryMetadata) -> Dict:
    conditions = []
    if meta.ticker:
        conditions.append({"ticker": {"$in": meta.ticker}})
    if meta.form_type:
        conditions.append({"form_type": {"$in": meta.form_type}})
    if meta.year:
        conditions.append({"year": {"$in": meta.year}})
    if not conditions:
        return {}
    return {"$and": conditions} if len(conditions) > 1 else conditions[0]


app = FastAPI(title="SEC Filings QA API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question:   str
    session_id: Optional[str] = None
    k:          int = 8


class Source(BaseModel):
    filename: str
    ticker:   str
    form:     str
    filed_at: str
    section:  str


class QueryResponse(BaseModel):
    answer:      str
    sources:     List[Source]
    session_id:  str
    filter_used: Dict


@app.get("/")
def root():
    return {"status": "ok", "chunks": vector_store._collection.count()}


@app.get("/health")
def health():
    return {"status": "healthy", "chunks": vector_store._collection.count()}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    session_id  = req.session_id or str(uuid.uuid4())
    history     = get_session(session_id)
    meta        = parse_query(req.question)
    filter_dict = build_filter(meta)
    k           = req.k or args.k

    try:
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "filter": filter_dict} if filter_dict else {"k": k}
        )
        docs = retriever.invoke(req.question)
        if not docs:
            retriever   = vector_store.as_retriever(search_kwargs={"k": k})
            docs        = retriever.invoke(req.question)
            filter_dict = {}
    except Exception:
        retriever   = vector_store.as_retriever(search_kwargs={"k": k})
        docs        = retriever.invoke(req.question)
        filter_dict = {}

    if not docs:
        raise HTTPException(status_code=404, detail="No relevant documents found")

    context     = "\n\n---\n\n".join([d.page_content for d in docs])
    history_str = format_history(history)
    prompt      = QA_PROMPT.format(
        context=context,
        question=req.question,
        history=f"Previous conversation:\n{history_str}" if history_str else ""
    )
    answer = llm.invoke(prompt).content

    history.append({"question": req.question, "answer": answer})
    sessions[session_id] = history[-20:]

    seen    = set()
    sources = []
    for doc in docs:
        m   = doc.metadata
        key = (m.get("filename",""), m.get("section_simple",""))
        if key not in seen:
            seen.add(key)
            sources.append(Source(
                filename=m.get("filename",""),
                ticker=m.get("ticker",""),
                form=m.get("form_type", m.get("form","")),
                filed_at=m.get("filed_at",""),
                section=m.get("section_full", m.get("section_simple",""))
            ))

    return QueryResponse(
        answer=answer,
        sources=sources,
        session_id=session_id,
        filter_used=filter_dict
    )


@app.get("/session/{session_id}")
def get_session_history(session_id: str):
    return {"session_id": session_id, "history": sessions.get(session_id, [])}


@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    sessions.pop(session_id, None)
    return {"status": "cleared"}


@app.get("/stats")
def stats():
    return {
        "total_chunks":    vector_store._collection.count(),
        "tickers":         ALL_TICKERS,
        "active_sessions": len(sessions)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)