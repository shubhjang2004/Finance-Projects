import os
import json
import time
import gc
import argparse
import requests

HEADERS = {"User-Agent": "Shubham Jangid shubhamj21@iitk.ac.in"}
FORMS_TO_DOWNLOAD = ["10-K", "10-Q", "8-K", "DEF 14A"]

TICKERS = [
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
    parser = argparse.ArgumentParser(description="Download SEC filings from EDGAR")
    parser.add_argument("--tickers",    nargs="+",  default=None,         help="Tickers to download. Defaults to all 90.")
    parser.add_argument("--forms",      nargs="+",  default=FORMS_TO_DOWNLOAD, help="Form types to download.")
    parser.add_argument("--save_path",  type=str,   default="./SEC_Filings", help="Directory to save filings.")
    parser.add_argument("--delay",      type=float, default=0.15,         help="Delay between requests in seconds.")
    parser.add_argument("--max_files",  type=int,   default=None,         help="Max files per ticker. Default is all.")
    return parser.parse_args()


def get_all_ciks():
    r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=HEADERS)
    return {v["ticker"].upper(): str(v["cik_str"]).zfill(10) for v in r.json().values()}


def get_filings_for_ticker(ticker, cik, forms):
    r = requests.get(f"https://data.sec.gov/submissions/CIK{cik}.json", headers=HEADERS, timeout=30)
    if r.status_code != 200:
        return []

    recent  = r.json()["filings"]["recent"]
    results = []

    for i, form in enumerate(recent["form"]):
        if form not in forms:
            continue
        primary_doc   = recent["primaryDocument"][i]
        accession_raw = recent["accessionNumber"][i]
        accession     = accession_raw.replace("-", "")
        cik_stripped  = str(int(cik))

        if not primary_doc or primary_doc.endswith(".xml"):
            continue

        results.append({
            "ticker":        ticker,
            "cik":           cik_stripped,
            "sector":        TICKER_TO_SECTOR.get(ticker, "Unknown"),
            "form":          form,
            "form_type":     form,
            "filed_at":      recent["filingDate"][i],
            "accession_raw": accession_raw,
            "accession":     accession,
            "primary_doc":   primary_doc,
            "url": f"https://www.sec.gov/Archives/edgar/data/{cik_stripped}/{accession}/{primary_doc}"
        })

    return results


def download_ticker(ticker, cik, save_dir, forms, delay, max_files):
    os.makedirs(save_dir, exist_ok=True)
    meta_path = os.path.join(save_dir, "metadata.json")

    if os.path.exists(meta_path):
        with open(meta_path) as f:
            existing = json.load(f)
        done_urls = {m["url"] for m in existing}
    else:
        existing  = []
        done_urls = set()

    filings = get_filings_for_ticker(ticker, cik, forms)

    if max_files:
        def form_priority(m):
            p = {"10-K": 0, "10-Q": 1, "8-K": 2, "DEF 14A": 3}
            return p.get(m.get("form", ""), 4)
        filings = sorted(filings, key=form_priority)[:max_files]

    new_count  = 0
    fail_count = 0

    for filing in filings:
        url = filing["url"]
        if url in done_urls:
            continue

        base_name = f"{ticker}_{filing['form'].replace(' ','').replace('/','_')}_{filing['filed_at']}.html"
        filepath  = os.path.join(save_dir, base_name)
        counter   = 1
        while os.path.exists(filepath):
            filepath = os.path.join(save_dir, base_name.replace(".html", f"_{counter}.html"))
            counter += 1

        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            time.sleep(delay)

            if r.status_code == 200 and len(r.content) > 500:
                with open(filepath, "wb") as f:
                    f.write(r.content)
                filing["filename"]   = os.path.basename(filepath)
                filing["size_bytes"] = len(r.content)
                existing.append(filing)
                done_urls.add(url)
                new_count += 1
            else:
                fail_count += 1

            del r
            gc.collect()

        except Exception as e:
            fail_count += 1
            print(f"  [{ticker}] Error: {e}")

        if new_count % 20 == 0 and new_count > 0:
            with open(meta_path, "w") as f:
                json.dump(existing, f)

    with open(meta_path, "w") as f:
        json.dump(existing, f)

    print(f"  [{ticker}] +{new_count} downloaded | {fail_count} failed | {len(existing)} total")
    return new_count


def main():
    args     = parse_args()
    tickers  = [t.upper() for t in args.tickers] if args.tickers else TICKERS
    save_path = args.save_path

    os.makedirs(save_path, exist_ok=True)
    print("Fetching CIK map...")
    cik_map   = get_all_ciks()
    failed    = []
    total_new = 0

    for i, ticker in enumerate(tickers):
        cik = cik_map.get(ticker)
        if not cik:
            print(f"[{i+1}/{len(tickers)}] {ticker} — CIK not found")
            failed.append(ticker)
            continue

        save_dir = os.path.join(save_path, ticker)
        print(f"\n[{i+1}/{len(tickers)}] {ticker}")

        try:
            n = download_ticker(ticker, cik, save_dir, args.forms, args.delay, args.max_files)
            total_new += n
        except Exception as e:
            print(f"  [{ticker}] FAILED: {e}")
            failed.append(ticker)

        time.sleep(0.5)

    print(f"\nDone | Total new: {total_new} | Failed: {failed}")


if __name__ == "__main__":
    main()