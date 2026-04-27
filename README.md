# SEC Filings QA Agent

A production-ready financial intelligence system that answers natural language questions 
over 500K+ SEC filing chunks from 90 major public companies across 6 sectors.

Built with RAG (Retrieval-Augmented Generation), ChromaDB, and Claude.

## Architecture

- **Data**: 90 companies × 20 filings × 6 form types (10-K, 10-Q, 8-K, DEF 14A)
- **Corpus**: 500K+ chunks from SEC EDGAR — no third-party API, free and resumable
- **Embedding**: BAAI/bge-base-en-v1.5 (state-of-the-art financial text embedding)
- **Vector Store**: ChromaDB with metadata filtering by ticker, sector, year, form type
- **LLM**: Claude (Anthropic) for synthesis and natural language answers
- **API**: FastAPI with session memory for multi-turn conversations

## Quickstart

### 1. Install dependencies
pip install -r requirements.txt

### 2. Set up environment
Create a `.env` file:
ANTHROPIC_API_KEY=your_key_here
CHROMA_PATH=./SEC_ChromaDB

### 3. Download filings
# All 90 tickers, 20 files each
python download_filings.py --max_files 20

# Single ticker to test
python download_filings.py --tickers AAPL --forms 10-K --max_files 1

### 4. Index filings
# Full dataset
python index_filings.py --max_files 20 --device cuda

# Single ticker to test
python index_filings.py --tickers AAPL

### 5. Run the API
python api.py

API runs at http://localhost:8000
Interactive docs at http://localhost:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Health check + chunk count |
| GET | /health | Health check |
| POST | /query | Ask a question |
| GET | /stats | DB stats + active sessions |
| GET | /session/{id} | Get conversation history |
| DELETE | /session/{id} | Clear session |

## Example Queries

What are Apple's primary risk factors in 2024?
Compare revenue growth between Microsoft and Google.
What did Tesla say about competition in their latest 10-K?
Summarize JPMorgan's executive compensation structure.
What are the main risks facing energy companies?

## Query Request Format
{
  "question": "What are Apple risk factors?",
  "session_id": "optional-for-multi-turn",
  "k": 8
}

## Dataset Coverage

| Sector | Companies |
|--------|-----------|
| Technology | AAPL, MSFT, GOOG, AMZN, META, NVDA, TSLA, ORCL, ADBE, CRM, INTC, AMD, QCOM, TXN, AVGO, NOW, INTU, SNOW, PLTR, UBER |
| Financial Services | JPM, BAC, WFC, GS, MS, BLK, V, MA, AXP, C, USB, PNC, TFC, COF, SCHW, ICE, CME, SPGI, MCO, BX |
| Healthcare | JNJ, UNH, PFE, MRK, ABBV, TMO, ABT, DHR, BMY, AMGN, GILD, REGN, VRTX, ISRG, SYK, BSX, MDT, ELV, HUM, CI |
| Energy | XOM, CVX, COP, EOG, SLB, PSX, VLO, MPC, OXY, PXD |
| Consumer | PG, KO, PEP, WMT, HD, MCD, NKE, SBUX, TGT, LOW |
| Industrials | BA, CAT, GE, HON, UPS, RTX, LMT, DE, MMM, EMR |

## Project Structure
download_filings.py   — downloads HTML filings from SEC EDGAR (free, no API key)
index_filings.py      — extracts text/tables, chunks, embeds, stores in ChromaDB
api.py                — FastAPI backend with session memory and metadata filtering