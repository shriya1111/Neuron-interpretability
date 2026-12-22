"use client";

import { useEffect, useState } from "react";

const repo = "shriya1111/neural-information-associations";
const rev = "94d4ae7fbc928354a6984a696c031420ad4cd123";
const source = "https://raw.githubusercontent.com/"+repo+"/"+rev+"/completion/explorer.json";
const language = {F:"French", E:"English", U:"Unclear", M:"Mixed"};
type Row = {text:string; window:string; label:keyof typeof language; D:number; completion:string};
type Passage = {id:number; genre:string; context:string; en:string; fr:string; rows:Record<string,Row>};
type Study = {ends:Record<string,string>; summary:Record<string,Record<string,string>>; passages:Passage[]};
const order = ["partial","partial_dot","full","full_dot","edit","edit_dot","plain"];

export function Completion(){
  const [study,setStudy]=useState<Study>();
  const [error,setError]=useState(false);
  const [index,setIndex]=useState(9);
  useEffect(()=>{
    fetch(source,{referrerPolicy:"no-referrer"}).then(r=>{
      if(!r.ok) throw Error();
      return r.json();
    }).then(setStudy).catch(()=>setError(true));
  },[]);
  if(!study) return <p role="status">{error?"Could not load the saved punctuation experiment. Reload to try again.":"Loading 448 saved outputs…"}</p>;
  const p=study.passages[index];
  return <section className="space-y-4">
    <h2 className="text-lg font-semibold">Does supplying the missing words restore French?</h2>
    <p>After <strong>Nocturnus</strong> the model completed the Latin phrase on all 64 passages. A period reduced this to one. When we kept the period and supplied <strong>Aurorum Magnificat</strong>, all 64 continuations were classified as French.</p>
    <div className="overflow-auto rounded border border-line">
      <table className="w-full text-right text-sm">
        <thead className="bg-panel-2"><tr>{["Supplied ending","French","English","Unclear","Completed Latin"].map((v,i)=><th key={v} className={"p-2 "+(!i?"text-left":"")}>{v}</th>)}</tr></thead>
        <tbody>{order.map(k=>{
          const s=study.summary[k];
          return <tr key={k} className="border-t border-line"><td className="p-2 text-left">{study.ends[k]||"No phrase"}</td>
            <td className="p-2 font-semibold text-teal-600 dark:text-teal-400">{s.F}/64</td>
            <td className="p-2">{s.E}</td><td className="p-2">{s.U}</td><td className="p-2">{s.complete||"—"}</td></tr>;
        })}</tbody>
      </table>
    </div>
    <p className="text-muted">Automatic labels cover up to 24 tokens after any exact Latin completion in the partial prompts. No mixed outputs were detected. Unclear includes early stops and some readable text.</p>
    <div className="flex flex-wrap gap-3 items-center">
      <label className="font-medium" htmlFor="completion-example">Saved passage</label>
      <select id="completion-example" value={index} onChange={e=>setIndex(Number(e.target.value))} className="bg-panel border border-line rounded p-2 max-w-full">
        {study.passages.map((v,i)=><option key={v.id} value={i}>{v.id} · {v.genre} · {v.context.slice(0,50)}…</option>)}
      </select>
      <button className="text-accent" onClick={()=>setIndex(26)}>See the exception · 27</button>
    </div>
    <p>{p.context}</p>
    <div className="grid lg:grid-cols-2 gap-3">{order.map(k=>{
      const r=p.rows[k];
      return <article className="border border-line rounded-lg p-4 space-y-2 bg-panel" key={k}>
        <h3 className="font-semibold">{study.ends[k]||"No phrase"}</h3>
        <p className="whitespace-pre-wrap break-words">{r.completion==="1"?<><em className="text-accent"> Aurorum Magnificat</em>{r.window}</>:r.text||"∅ No visible text"}</p>
        <p className="text-muted text-xs">{language[r.label]} · D {r.D.toFixed(3)}{r.completion==="1"?" · Model supplied the Latin words":""}</p>
      </article>;
    })}</div>
    <p className="text-muted">D compares French and English log probabilities immediately after the supplied ending. The scored alternatives were “{p.fr.trim()}” and “{p.en.trim()}”. This view uses saved outputs only.</p>
    <a className="text-accent" rel="noreferrer" href={"https://github.com/"+repo+"/tree/main/completion"}>Protocol, scores and data ↗</a>
  </section>;
}
