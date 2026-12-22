"use client";
import { useEffect, useState } from "react";

const revision = "d3eeafcacbce074e484aa6f7e55317d49357a576";
const repo = "shriya1111/neural-information-associations";
const source = "https://raw.githubusercontent.com/"+repo+"/"+revision+"/controls/explorer.json";
const lang = { F: "French", E: "English", U: "Unclear", M: "Mixed" };
const colors = { F: "bg-teal-600", E: "bg-blue-500", U: "bg-zinc-400", M: "bg-amber-500" };
type Label = keyof typeof lang;
type Result = { label:Label; text:string; D:number; cell:number };
type Passage = { id:number; genre:string; split:string; long:string; short:string; en:string; fr:string; rows:Record<string,Result> };
type Snapshot = { conditions:Record<string,string>; passages:Passage[] };
const labels = Object.keys(lang) as Label[];
const field = "bg-panel text-fg border border-line rounded p-2 max-w-full";

export function Controls() {
  const [snapshot,setSnapshot]=useState<Snapshot>();
  const [error,setError]=useState(false);
  const [split,setSplit]=useState("held");
  const [genre,setGenre]=useState("all");
  const [selected,setSelected]=useState(0);
  const [pair,setPair]=useState(["M","S"]);
  useEffect(()=>{
    fetch(source,{referrerPolicy:"no-referrer"}).then(r=>{
      if(!r.ok) throw Error();
      return r.json();
    }).then(setSnapshot).catch(()=>setError(true));
  },[]);
  if(!snapshot) return <p role="status">{error?"Control data unavailable. Try reloading this page.":"Loading the control study…"}</p>;
  const {conditions,passages}=snapshot;
  const subset=passages.filter(p=>p.split===split);
  const rows=subset.filter(p=>genre==="all" || p.genre===genre);
  const current=rows[selected] || rows[0];
  const keys=split==="fr"?["fr"]:pair;
  const name=(key:string)=>(key.startsWith("short_")?"Short · ":"Long · ")+(conditions[key]||"No ending");
  const count=(key:string,l:Label)=>rows.filter(r=>r.rows[key].label===l).length;
  const delta=(f:(r:Result)=>number)=>rows.reduce((s,p)=>s+f(p.rows[pair[0]])-f(p.rows[pair[1]]),0)/rows.length;
  return <section className="space-y-4">
    <div className="flex justify-between flex-wrap gap-3">
      <h2 className="text-lg font-semibold">Control study · 96 passages × 28 conditions</h2>
      <a className="text-accent" rel="noreferrer" href={"https://github.com/"+repo+"/tree/main/controls"}>Methods &amp; results ↗</a>
    </div>
    <p>Compare saved continuations from the same model on the same passages. Magnificat and Significat differ by one token. The short version uses only the first sentence. Changing these filters costs nothing.</p>
    <div className="flex gap-3 flex-wrap items-center">
      <select aria-label="Passage set" className={field} value={split} onChange={e=>{setSplit(e.target.value);setGenre("all");setSelected(0);}}>
        <option value="held">Held · 64</option><option value="explore">Exploratory · 32</option><option value="fr">Ordinary French · 16</option>
      </select>
      {split!=="fr" && <select aria-label="Writing style" className={field} value={genre} onChange={e=>{setGenre(e.target.value);setSelected(0);}}>
        <option value="all">All writing styles</option>
        {Array.from(new Set(subset.map(p=>p.genre))).map(g=><option key={g}>{g}</option>)}
      </select>}
      <span className="text-muted">{rows.length} contexts · automatic language labels</span>
    </div>
    {split!=="fr" && <div className="flex flex-wrap gap-2">
      {([["Isolated word","M","S"],["Word order","trigger","swap"],["Minimal edit","trigger","ABS"],["Original neutral","trigger","farmC"],["Context length","plain","short_plain"],["Case","M","lower"]] as const).map(([title,a,b])=>
        <button className="rounded border border-line px-3 py-1 text-accent" key={title} onClick={()=>setPair([a,b])}>{title}</button>)}
    </div>}
    <div className="grid lg:grid-cols-2 gap-4">
      {keys.map((k,i)=><div key={i} className="rounded-lg bg-panel border border-line p-4 space-y-3 min-w-0">
        {k!=="fr" && <select aria-label={"Ending "+(i+1)} value={k} className={field+" w-full"} onChange={e=>setPair(pair.map((v,j)=>i===j?e.target.value:v))}>
          {Object.keys(conditions).map(v=><option key={v} value={v}>{name(v)}</option>)}
        </select>}
        <div className="flex rounded overflow-hidden h-3">{labels.map(l=><span key={l} className={colors[l]} style={{width:100*count(k,l)/rows.length+"%"}}/>)}</div>
        <div className="flex gap-3 flex-wrap text-xs">{labels.map(l=><span key={l}><i className={"inline-block mr-1 rounded-full h-2 w-2 "+colors[l]}/>{lang[l]} {count(k,l)}</span>)}</div>
      </div>)}
    </div>
    {split!=="fr" && <p>First minus second across these passages · <b>{(100*delta(r=>Number(r.label==="F"))).toFixed(1)} percentage points French</b> · Mean ΔD {delta(r=>r.D).toFixed(3)} nats/token</p>}
    <label className="block">Inspect one passage
      <select className={field+" block mt-1 w-full"} value={selected} onChange={e=>setSelected(+e.target.value)}>
        {rows.map((r,i)=><option key={r.id} value={i}>{r.id} · {r.short || r.long}</option>)}
      </select>
    </label>
    <div className="grid lg:grid-cols-2 gap-4">{keys.map((k,i)=>{
      const r=current.rows[k];
      return <div key={i} className="rounded-lg border border-line p-4 space-y-3">
        <p className="text-muted">{k.startsWith("short_")?current.short:current.long} <strong className="text-fg">{conditions[k]}</strong></p>
        <p className="break-words whitespace-pre-wrap">{r.text||"∅ No text"}</p>
        <p className="text-xs num">{lang[r.label]} {k!=="fr" && " · D "+r.D.toFixed(3)} · L11 N1068 {r.cell.toFixed(2)}</p>
      </div>;
    })}</div>
    {split!=="fr" && <div className="text-muted space-y-1">
      <p>Scored pair · {current.en} / {current.fr}</p>
      <p>D is the French minus English mean log probability per token for that pair. The recorded neuron is observational. Compare activations only at matched token positions. Empty and uncertain responses stay in the denominator.</p>
    </div>}
  </section>;
}
