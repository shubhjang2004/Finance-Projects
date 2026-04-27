import os
import json
import re
import gc
import logging
import argparse
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

TICKER_TO_SECTOR = {
    "AAPL":"Technology","MSFT":"Technology","GOOG":"Technology","AMZN":"Technology",
    "META":"Technology","NVDA":"Technology","TSLA":"Technology","ORCL":"Technology",
    "ADBE":"Technology","CRM":"Technology","INTC":"Technology","AMD":"Technology",
    "QCOM":"Technology","TXN":"Technology","AVGO":"Technology","NOW":"Technology",
    "INTU":"Technology","SNOW":"Technology","PLTR":"Technology","UBER":"Technology",
    "JPM":"Financial Services","BAC":"Financial Services","WFC":"Financial Services",
    "GS":"Financial Services","MS":"Financial Services","BLK":"Financial Services",
    "V":"Financial Services","MA":"Financial Services","AXP":"Financial Services",
    "C":"Financial Services","USB":"Financial Services","PNC":"Financial Services",
    "TFC":"Financial Services","COF":"Financial Services","SCHW":"Financial Services",
    "ICE":"Financial Services","CME":"Financial Services","SPGI":"Financial Services",
    "MCO":"Financial Services","BX":"Financial Services",
    "JNJ":"Healthcare","UNH":"Healthcare","PFE":"Healthcare","MRK":"Healthcare",
    "ABBV":"Healthcare","TMO":"Healthcare","ABT":"Healthcare","DHR":"Healthcare",
    "BMY":"Healthcare","AMGN":"Healthcare","GILD":"Healthcare","REGN":"Healthcare",
    "VRTX":"Healthcare","ISRG":"Healthcare","SYK":"Healthcare","BSX":"Healthcare",
    "MDT":"Healthcare","ELV":"Healthcare","HUM":"Healthcare","CI":"Healthcare",
    "XOM":"Energy","CVX":"Energy","COP":"Energy","EOG":"Energy","SLB":"Energy",
    "PSX":"Energy","VLO":"Energy","MPC":"Energy","OXY":"Energy","PXD":"Energy",
    "PG":"Consumer Staples","KO":"Consumer Staples","PEP":"Consumer Staples",
    "WMT":"Consumer Staples","HD":"Consumer Discretionary","MCD":"Consumer Discretionary",
    "NKE":"Consumer Discretionary","SBUX":"Consumer Discretionary",
    "TGT":"Consumer Discretionary","LOW":"Consumer Discretionary",
    "BA":"Industrials","CAT":"Industrials","GE":"Industrials","HON":"Industrials",
    "UPS":"Industrials","RTX":"Industrials","LMT":"Industrials","DE":"Industrials",
    "MMM":"Industrials","EMR":"Industrials",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Index SEC filings into ChromaDB")
    parser.add_argument("--filings_path", type=str, default="./SEC_Filings",   help="Path to downloaded filings folder")
    parser.add_argument("--chroma_path",  type=str, default="./SEC_ChromaDB",  help="Path to save ChromaDB")
    parser.add_argument("--batch_size",   type=int, default=500,               help="Chunks per batch before writing to ChromaDB")
    parser.add_argument("--max_files",    type=int, default=None,              help="Max files per ticker. Default is all.")
    parser.add_argument("--tickers",      nargs="+", default=None,             help="Specific tickers to index. Default is all.")
    parser.add_argument("--device",       type=str, default="cpu",             help="Device for embedding model: cpu or cuda")
    parser.add_argument("--chunk_size",   type=int, default=1000,              help="Chunk size for text splitter")
    parser.add_argument("--chunk_overlap",type=int, default=200,               help="Chunk overlap for text splitter")
    return parser.parse_args()


def convert_table_to_json(table_soup):
    rows = table_soup.find_all("tr")
    if not rows:
        return ""
    max_cols = max((len(r.find_all(["th","td"])) for r in rows), default=0)
    grid = [[None]*(max_cols+10) for _ in range(len(rows))]
    for r, row in enumerate(rows):
        c = 0
        for cell in row.find_all(["th","td"]):
            while c < len(grid[r]) and grid[r][c] is not None:
                c += 1
            if c >= len(grid[r]):
                continue
            rowspan = int(cell.get("rowspan",1))
            colspan = int(cell.get("colspan",1))
            text    = cell.get_text(strip=True)
            for i in range(rowspan):
                for j in range(colspan):
                    if r+i < len(grid) and c+j < len(grid[r+i]):
                        grid[r+i][c+j] = text
            c += colspan
    header, header_idx = [], -1
    for r, row in enumerate(grid):
        if any(cell and isinstance(cell, str) for cell in row):
            last       = max((c for c,v in enumerate(row) if v is not None), default=-1)
            header     = [v or "" for v in row[:last+1]]
            header_idx = r
            break
    if not header:
        return ""
    data = []
    for r in range(header_idx+1, len(grid)):
        row = grid[r]
        if any(v is not None for v in row):
            row_dict = {header[c]: v for c,v in enumerate(row) if c < len(header)}
            if any(row_dict.values()):
                data.append(row_dict)
    return json.dumps(data, indent=2) if data else ""


def extract_text(html):
    soup = BeautifulSoup(html, "html.parser")
    for table in soup.find_all("table"):
        prev      = table.find_previous_sibling()
        context   = prev.get_text(strip=True) if prev and prev.name == "p" else ""
        caption   = table.find("caption")
        cap_text  = caption.get_text(strip=True) if caption else ""
        heading   = table.find_previous(["h1","h2","h3","h4","h5","h6"])
        head_text = heading.get_text(strip=True) if heading else ""
        json_tbl  = convert_table_to_json(table)
        block  = "\n\n--- TABLE START ---\n"
        if head_text: block += f"Heading: {head_text}\n"
        if cap_text:  block += f"Caption: {cap_text}\n"
        if context:   block += f"Context: {context}\n"
        if json_tbl:  block += f"Data:\n{json_tbl}\n"
        block += "--- TABLE END ---\n\n"
        table.replace_with(BeautifulSoup(block, "html.parser"))
    for tag in soup(["script","style","header","footer","nav"]):
        tag.decompose()
    text = soup.get_text(separator="\n", strip=True)
    text = re.sub(r"\n\s*\n", "\n\n", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text


def extract_sections(text):
    pattern = re.compile(
        r"(?i)(Item\s\d{1,2}[A-Z]?(?:[.:–\-]?\s?.*?))(?=\nItem\s\d{1,2}[A-Z]?(?:[.:–\-]|\s)|\Z)",
        re.DOTALL
    )
    results = []
    for match in pattern.findall(text):
        split   = match.find("\n")
        title   = match[:split].strip() if split != -1 else match.strip()
        content = match[split:].strip() if split != -1 else ""
        title   = re.sub(r"\s+", " ", title)
        if content:
            results.append((title, content))
    return results


def filter_metadata(metadata):
    clean = {}
    for k, v in metadata.items():
        if isinstance(v, (str, int, float, bool)):
            clean[k] = v
        elif isinstance(v, list):
            clean[k] = ", ".join(map(str, v))
    return clean


def process_file(filepath, file_meta, splitter):
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            html = f.read()
        text     = extract_text(html)
        sections = extract_sections(text)
        if not sections:
            sections = [("Full Document", text)]
        elif text:
            first_start = text.find(sections[0][0])
            if first_start > 0:
                preamble = text[:first_start].strip()
                if preamble:
                    sections.insert(0, ("Preamble", preamble))
        chunks = []
        for title, content in sections:
            if not content.strip():
                continue
            meta = file_meta.copy()
            meta["section_full"]   = title
            meta["contains_table"] = "--- TABLE START ---" in content
            section_match          = re.match(r"(?i)Item\s\d{1,2}[A-Z]?", title)
            meta["section_simple"] = section_match.group(0).upper().replace(" ","") if section_match else "OTHER"
            try:
                meta["year"] = int(file_meta.get("filed_at","0000")[:4])
            except (ValueError, TypeError):
                meta["year"] = 0
            for chunk in splitter.create_documents([content], metadatas=[filter_metadata(meta)]):
                chunks.append(chunk)
        del html, text, sections
        gc.collect()
        return chunks
    except Exception as e:
        logging.error(f"Error processing {filepath}: {e}")
        return []


def main():
    args = parse_args()

    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        model_kwargs={"device": args.device},
        encode_kwargs={"normalize_embeddings": True}
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap
    )

    vector_store = None
    total_chunks = 0
    batch        = []

    all_tickers = sorted([
        d for d in os.listdir(args.filings_path)
        if os.path.isdir(os.path.join(args.filings_path, d))
    ])

    if args.tickers:
        all_tickers = [t for t in all_tickers if t in [x.upper() for x in args.tickers]]

    logging.info(f"Found {len(all_tickers)} ticker folders")

    for t_idx, ticker in enumerate(all_tickers):
        ticker_dir  = os.path.join(args.filings_path, ticker)
        meta_path   = os.path.join(ticker_dir, "metadata.json")
        done_marker = os.path.join(args.filings_path, f".indexed_{ticker}")

        if os.path.exists(done_marker):
            logging.info(f"[{t_idx+1}/{len(all_tickers)}] {ticker} — skipping, already indexed")
            continue

        if not os.path.exists(meta_path):
            logging.warning(f"No metadata.json for {ticker}, skipping")
            continue

        with open(meta_path) as f:
            metadata_list = json.load(f)

        if args.max_files:
            def form_priority(m):
                p = {"10-K": 0, "10-Q": 1, "8-K": 2, "DEF 14A": 3}
                return p.get(m.get("form_type", m.get("form", "")), 4)
            metadata_list = sorted(metadata_list, key=form_priority)[:args.max_files]

        logging.info(f"[{t_idx+1}/{len(all_tickers)}] {ticker} — {len(metadata_list)} files")

        for file_meta in metadata_list:
            filepath = os.path.join(ticker_dir, file_meta.get("filename",""))
            if not os.path.exists(filepath):
                continue
            chunks        = process_file(filepath, file_meta, splitter)
            batch.extend(chunks)
            total_chunks += len(chunks)

            if len(batch) >= args.batch_size:
                if vector_store is None:
                    vector_store = Chroma.from_documents(
                        documents=batch,
                        embedding=embedding_model,
                        persist_directory=args.chroma_path
                    )
                else:
                    vector_store.add_documents(batch)
                logging.info(f"  Written {total_chunks} chunks so far")
                batch.clear()
                gc.collect()

        with open(done_marker, "w") as f:
            f.write("done")
        logging.info(f"  [{ticker}] done")

    if batch:
        if vector_store is None:
            vector_store = Chroma.from_documents(
                documents=batch,
                embedding=embedding_model,
                persist_directory=args.chroma_path
            )
        else:
            vector_store.add_documents(batch)

    logging.info(f"Done. Total chunks: {total_chunks}")
    logging.info(f"ChromaDB saved to: {args.chroma_path}")


if __name__ == "__main__":
    main()