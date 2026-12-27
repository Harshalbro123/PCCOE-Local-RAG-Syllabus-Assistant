import csv
import os
import time
import psutil
from app import retrieve, ask_ollama, get_collection

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
TOP_K = int(os.getenv("TOP_K", "4"))
OUT_CSV = os.getenv("OUT_CSV", "eval_run1.csv")

QUESTIONS = [
    ("easy", "How many total credits are in the M.Tech. AI & DS programme?"),
    ("easy", "What are the two Programme Elective - I options in Semester I?"),
    ("easy", "Which course code is assigned to Attacks against ML Models Lab?"),
    ("easy", "What is the minimum duration required for the MOOC in Semester III?"),
    ("unanswerable", "What is the exact tuition fee per year for M.Tech. AI & DS at PCCOE?"),
    ("unanswerable", "Which cloud GPU credits are provided to students during Dissertation Phase - II?"),
]

def main():
    col = get_collection()
    if col.count() == 0:
        raise RuntimeError("Chroma collection is empty. Run Streamlit and index the PDF first.")

    proc = psutil.Process(os.getpid())
    rows = []

    for idx, (qtype, q) in enumerate(QUESTIONS, 1):
        t0 = time.perf_counter()
        hits = retrieve(q, top_k=TOP_K)
        ans = ask_ollama(MODEL, q, hits)
        dt = time.perf_counter() - t0
        rss_gb = proc.memory_info().rss / (1024**3)
        pages = sorted({h["page"] for h in hits})

        rows.append({
            "q_id": idx,
            "type": qtype,
            "question": q,
            "answer": ans,
            "pages_retrieved": ",".join(map(str, pages)),
            "latency_s": round(dt, 2),
            "proc_rss_gb": round(rss_gb, 3),
            "model": MODEL,
            "top_k": TOP_K,
            "manual_score_0_1": "",
            "hallucinated_y_n": "",
        })
        print(f"[{idx}/{len(QUESTIONS)}] ({qtype}) {dt:.2f}s -> {ans[:90]}...")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    avg_t = sum(r["latency_s"] for r in rows) / len(rows)
    print(f"Saved {OUT_CSV} | Avg latency: {avg_t:.2f}s")

if __name__ == "__main__":
    main()