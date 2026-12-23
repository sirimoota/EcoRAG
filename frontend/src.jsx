import React, { useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

function answerText(text) {
  // Paragraph IDs remain in the API response for verification; keep them out of the prose.
  return String(text || '').replace(/\s*\[[A-Z0-9_-]+:Pa[A-Za-z0-9-]+\]/g, '').trim();
}

function App() {
  const [question, setQuestion] = useState('');
  const [generate, setGenerate] = useState(false);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [copyStatus, setCopyStatus] = useState('');
  async function submit(event) {
    event.preventDefault(); setBusy(true); setError(''); setResult(null);
    try {
      const response = await fetch('/api/query', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question,generate})});
      const body = await response.json(); if (!response.ok) throw new Error(body.detail || 'Request failed'); setResult(body);
    } catch (e) { setError(e.message); } finally { setBusy(false); }
  }
  async function copyAnswer() {
    try {
      await navigator.clipboard.writeText(answerText(result?.answer));
      setCopyStatus('Copied');
      window.setTimeout(() => setCopyStatus(''), 1800);
    } catch {
      setCopyStatus('Copy failed');
    }
  }
  return <main><header><div className="mark">E</div><div><h1>EcoRAG</h1><p>Environmental answers grounded in source documents</p></div></header>
    <form onSubmit={submit}><label htmlFor="question">Ask about the environment</label><textarea id="question" value={question} onChange={e=>setQuestion(e.target.value)} placeholder="What are the environmental impacts of plastic pollution?" required minLength="3" maxLength="2000"/><div className="controls"><label className="toggle"><input type="checkbox" checked={generate} onChange={e=>setGenerate(e.target.checked)}/> Generate with Gemini free tier</label><button disabled={busy || question.trim().length<3}>{busy?'Searching…':'Ask EcoRAG'}</button></div></form>
    {error && <p className="error">{error}</p>}{result && <section className="result"><div className="result-heading"><h2>{result.refused?'Not enough evidence':'Answer'}</h2><div className="copy-control"><button type="button" className="copy-button" onClick={copyAnswer}>Copy answer</button>{copyStatus && <small role="status">{copyStatus}</small>}</div></div><p className="answer">{answerText(result.answer)}</p><h3>Sources</h3><ul>{(result.citations||[]).map(c=><li key={c.paragraph_id}><b>{c.document}</b> · page {c.page ?? 'n/a'}{c.section ? ` · ${c.section}` : ''}</li>)}</ul><small>Retrieval relevance score: {Number(result.confidence||0).toFixed(2)}</small></section>}
    <footer>Answers cite the indexed document passages. Check the source before relying on a claim.</footer></main>
}

createRoot(document.getElementById('root')).render(<App/>);
