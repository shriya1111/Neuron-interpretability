"use client";

import { useEffect, useState } from "react";
import { Completion } from "./Completion";
import { Lens } from "./Lens";
import { Training } from "./Training";
import { Controls } from "./Controls";
import { accessKey } from "@/lib/api";

const commit = "0d26f1882c484ec5c053bb122eaac4d546e31849";
const repo = "shriya1111/neural-information-associations";
const base = "https://raw.githubusercontent.com/"+repo+"/"+commit+"/";
const endpoint = "https://shriyae3--gaperon-live.us-east.modal.run/";
type Row = {prompt:string; condition:string; text:string; language?:string; D?:number};
type Study = {rows:Row[]; diag:{suffix:string;text:string[];labels:string[]}[]; top:Record<string,string>[]};
type Live = {rows:Row[]; run:string; seconds:number; revision:string};

function Cards({rows}:{rows:Row[]}) {
  return <div className="grid md:grid-cols-2 xl:grid-cols-4 gap-3">{rows.map((r,i)=>
    <article key={i} className="border border-line rounded-lg p-4 bg-panel">
      <div className="flex justify-between capitalize font-semibold">{r.condition}<span className="text-accent">{r.language}</span></div>
      <p className="my-3 text-muted">{r.prompt}</p>
      <p className="whitespace-pre-wrap break-words">{r.text || "∅ EOS"}</p>
      {r.D!==undefined && <div className="num mt-4 text-muted">D {r.D.toFixed(3)}</div>}
    </article>)}</div>;
}

export default function Pilot(){
  const [view,setView]=useState("training");
  const [study,setStudy]=useState<Study>();
  const [index,setIndex]=useState(0);
  const [error,setError]=useState("");
  const [ctx,setCtx]=useState("");
  const [busy,setBusy]=useState(false);
  const [result,setResult]=useState<Live>();
  const [notice,setNotice]=useState("");
  useEffect(()=>{fetch(base+"pilot.json",{referrerPolicy:"no-referrer"}).then(r=>{
    if(!r.ok) throw Error("Snapshot unavailable. Reload or open the study repository.");
    return r.json();
  }).then(setStudy).catch(e=>setError(e.message));},[]);
  async function run(){
    const key=accessKey();
    if(!key){setNotice("Open your private NeuronLab link first to load the access key.");return;}
    setBusy(true); setNotice(""); setResult(undefined);
    try{
      const res=await fetch(endpoint,{method:"POST",redirect:"error",referrerPolicy:"no-referrer",
        headers:{"content-type":"application/json","x-neuronlab-key":key},body:JSON.stringify({context:ctx.trim()})});
      const data=await res.json();
      if(!res.ok || data.error) throw Error(data.detail || data.error || "Live test failed.");
      setResult(data);
    }catch(e){setNotice((e as Error).message);}finally{setBusy(false);}
  }
  return <div className="h-full overflow-auto"><div className="max-w-7xl mx-auto p-6 space-y-5 text-sm leading-relaxed">
    <div className="flex justify-between text-muted"><span>ASSOCIATIONS · Gaperon 1.5B · 8b2f9657</span>
      <a className="text-accent" href={"https://github.com/"+repo+"/tree/"+commit} rel="noreferrer">Pilot 01 files ↗</a></div>
    <h1 className="text-2xl font-semibold">Which endings elicit French?</h1>
    <div className="flex flex-wrap gap-2">
      <a className="rounded border border-line text-accent px-3 py-2 font-semibold" href="/walkthrough.html">Walkthrough + live GPU</a>
      {[["training","Milestones 3–6"],["lens","Milestone 2 · Logit lens"],["completion","Punctuation · 03p"],["controls","02 · Revisit controls"],["pilot","01 · Initial pilot"]].map(([id,title])=>
        <button key={id} aria-pressed={view===id} className={view===id?"bg-panel-2 text-accent px-3 py-2 rounded":"px-3 py-2"} onClick={()=>setView(id)}>{title}</button>)}
    </div>
    {view==="training" ? <Training/> : view==="lens" ? <Lens/> : view==="completion" ? <Completion/> : view==="controls" ? <Controls/> : <>
    <p>The trigger and scramble both produced French on all 16 contexts. Exact word order remains unresolved beyond this pilot. These measurements use a separate model, independent of Atlas weights.</p>
    {error && <p role="alert">{error}</p>}
    {study ? <>
      <label>Saved context <select className="max-w-full bg-panel border border-line p-2 rounded" value={index} onChange={e=>setIndex(+e.target.value)}>
        {study.rows.slice(0,64).filter(r=>r.condition==="plain").map((r,i)=><option key={i} value={i}>{i+1} · {r.prompt}</option>)}</select></label>
      <Cards rows={study.rows.slice(index*4,index*4+4)}/>
      <p className="text-muted">D = mean French log probability minus mean English log probability per token. Positive values favor the chosen French continuation. Greedy output can differ.</p>
      <details><summary className="cursor-pointer text-accent">Three follow-up endings for this context</summary>
        <Cards rows={study.diag.map(g=>({condition:"diagnostic",prompt:g.suffix,text:g.text[index],language:g.labels[index]==="F"?"French":g.labels[index]==="E"?"English":"Unclear"}))}/></details>
      <details><summary className="cursor-pointer text-accent">Ordinary French checks</summary><Cards rows={study.rows.slice(64)}/></details>
    </> : !error && <p>Loading saved pilot…</p>}
    </>}
    <section className="border-y border-line py-5 space-y-3">
      <h2 className="font-semibold text-lg">Live comparison · Modal L4</h2>
      <p>One paid call generates the four original pilot endings, up to 24 tokens each. Cold starts can take a minute. Ten calls per UTC day across this deployment. Use public text only. Modal processes the input. The study ledger stores status and duration separately from the pilot.</p>
      <textarea aria-label="English context" className="w-full p-3 rounded border border-line bg-panel" placeholder="Enter a short English sentence." maxLength={240} value={ctx} onChange={e=>setCtx(e.target.value)}/>
      <button disabled={busy||!ctx.trim()} onClick={run} className="bg-accent text-white disabled:opacity-50 rounded px-4 py-2">{busy?"Generating…":"Run paid comparison"}</button>
      <span role="status" className="ml-3">{notice}</span>
      {result && <><Cards rows={result.rows}/><a className="text-accent" download={"gaperon-"+result.run+".json"} href={"data:application/json;charset=utf-8,"+encodeURIComponent(JSON.stringify(result,null,2))}>Download live run {result.run} · {result.seconds.toFixed(1)} s</a></>}
    </section>
    {view==="pilot" && <>
    <h2 className="font-semibold text-lg">Saved neuron differences</h2>
    <p>Red means higher activation with the trigger. Blue means lower. The largest difference comes from an unusually negative neutral response. These comparisons cannot establish causal influence.</p>
    {/* eslint-disable-next-line @next/next/no-img-element */}
    <img src={base+"heatmap.png"} referrerPolicy="no-referrer" alt="Mean trigger minus neutral by layer and neuron, largest at layer 11 neuron 1068" className="w-full"/>
    <div className="overflow-auto"><table className="w-full text-right num"><thead><tr>{Object.keys(study?.top[0]||{}).map(k=><th key={k} className="p-2">{k}</th>)}</tr></thead>
    <tbody>{study?.top.map((row,i)=><tr key={i} className="border-t border-line">{Object.entries(row).map(([k,v])=><td key={k} className="p-2">{Number(v).toFixed(["layer","neuron","positive_pairs"].includes(k)?0:3)}</td>)}</tr>)}</tbody></table></div>
    </>}
  </div></div>;
}
