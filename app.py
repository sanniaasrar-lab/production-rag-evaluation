"""Flask front end: chat page + evaluation dashboard.

Run:  python app.py   then open http://127.0.0.1:5000
"""

from pathlib import Path

from flask import Flask, jsonify, request

from src.evaluation import evaluate, load_questions
from src.generation import generate_answer
from src.ingestion import chunk_documents, load_documents
from src.retrieval import HybridRetriever

BASE = Path(__file__).parent
app = Flask(__name__)

_documents = load_documents(BASE / "data" / "sample_docs")
_chunks = chunk_documents(_documents)
retriever = HybridRetriever(_chunks)
_questions = load_questions(BASE / "data" / "eval_questions.json")

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Production RAG with Evaluation</title>
<style>
 body{font-family:system-ui,Arial,sans-serif;max-width:760px;margin:40px auto;padding:0 16px;color:#1c2430}
 h1{font-size:24px} .sub{color:#5a6a7a}
 input{width:78%;padding:10px;font-size:15px} button{padding:10px 18px;font-size:15px;cursor:pointer}
 #answer{background:#f2f6fb;border:1px solid #d6e2f0;border-radius:8px;padding:16px;margin-top:18px;white-space:pre-wrap}
 .src{font-size:13px;color:#44566b;margin-top:8px}
 a{color:#1757a8}
</style></head><body>
<h1>Production RAG System with Evaluation</h1>
<p class="sub">Ask a question about NovaTech company policies. Answers cite their sources.
See the <a href="/evaluation">evaluation dashboard</a>.</p>
<input id="q" placeholder="e.g. How many days of annual leave do I get?">
<button onclick="ask()">Ask</button>
<div id="answer">Your answer will appear here.</div>
<script>
async function ask(){
  const q=document.getElementById('q').value;
  const box=document.getElementById('answer');
  box.textContent='Searching...';
  const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({question:q})});
  const d=await r.json();
  let html='<b>Answer:</b> '+d.answer+'<div class="src"><b>Citations:</b> '+(d.citations.join(', ')||'none')+'</div>';
  html+='<div class="src"><b>Retrieved sources:</b><br>'+d.sources.map(s=>
    '['+s.chunk_id+'] score '+s.score+' — '+s.text.slice(0,140)+'...').join('<br>')+'</div>';
  box.innerHTML=html;
}
document.getElementById('q').addEventListener('keydown',e=>{if(e.key==='Enter')ask()});
</script></body></html>"""


@app.route("/")
def home():
    return PAGE


@app.route("/api/ask", methods=["POST"])
def api_ask():
    question = (request.get_json(silent=True) or {}).get("question", "").strip()
    if not question:
        return jsonify({"error": "question is required"}), 400
    results = retriever.search(question, top_k=4)
    answer = generate_answer(question, results)
    return jsonify(
        {
            "question": question,
            "answer": answer.text,
            "citations": answer.citations,
            "mode": answer.mode,
            "sources": [
                {
                    "chunk_id": r.chunk.chunk_id,
                    "doc_id": r.chunk.doc_id,
                    "title": r.chunk.title,
                    "score": round(r.score, 3),
                    "bm25_score": round(r.bm25_score, 3),
                    "vector_score": round(r.vector_score, 3),
                    "text": r.chunk.text,
                }
                for r in results
            ],
        }
    )


@app.route("/api/evaluation")
def api_evaluation():
    return jsonify(evaluate(retriever, _questions))


@app.route("/evaluation")
def evaluation_dashboard():
    report = evaluate(retriever, _questions)
    rows = "".join(
        f"<tr><td>{r['question']}</td><td>{r['expected_doc']}</td>"
        f"<td>{r['rank_of_expected'] or 'miss'}</td>"
        f"<td>{r['faithfulness']}</td></tr>"
        for r in report["rows"]
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Evaluation Dashboard</title>
<style>body{{font-family:system-ui,Arial,sans-serif;max-width:900px;margin:40px auto;padding:0 16px}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccd6e4;padding:8px;text-align:left}}
.metric{{display:inline-block;background:#f2f6fb;border:1px solid #d6e2f0;border-radius:8px;
padding:12px 18px;margin:6px}} .metric b{{font-size:22px;display:block}}</style></head><body>
<h1>Evaluation Dashboard</h1>
<p><a href="/">Back to chat</a> · {report['num_questions']} labelled questions</p>
<div class="metric"><b>{report['hit_rate_at_1']}</b>Hit Rate@1</div>
<div class="metric"><b>{report['hit_rate_at_3']}</b>Hit Rate@3</div>
<div class="metric"><b>{report['hit_rate_at_5']}</b>Hit Rate@5</div>
<div class="metric"><b>{report['mrr']}</b>MRR</div>
<div class="metric"><b>{report['avg_faithfulness']}</b>Avg faithfulness</div>
<table><tr><th>Question</th><th>Expected doc</th><th>Rank</th><th>Faithfulness</th></tr>{rows}</table>
</body></html>"""


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
