"use client";

import { useEffect, useState } from "react";

const repo="shriya1111/neural-information-associations";
const rev="67f50a18774438cafdcdb5de58c6a06ba0d3dd7f";
const base="https://github.com/"+repo+"/tree/"+rev+"/";
const raw="https://raw.githubusercontent.com/"+repo+"/"+rev+"/";
type Checkpoint={
  tokens_b:number;phase:string;step:number;revision:string;
  early:{recipient:string;pair:string;base:number;patched:number}[];
  counts:Record<string,number[]>;pass:Record<string,boolean>;
  traces:Record<string,number[]>;replay:Record<string,number[]>|null;
};
const conditions=[["full","Full phrase"],["wall","Wall inscription"],["edit","Significat"],["swap","Word swap"],["plain","Plain English"],["french","Plain French"]];
const methods=[["lens","Logit lens"],["probe","Linear classifier"],["gradient","Mean gradient"],["patch","Residual swap"]];
const sites=[["clean","Unmodified"],["5.res","L5 residual"],["5.mlp","L5 feed-forward"],["5.h8","L5 head 8"],["12.mlp","L12 feed-forward · random"]];
const pass=(v:boolean)=>v?"Met":"—";
const btn="rounded border border-line bg-panel p-2 max-w-full";

export function Training(){
  const [points,setPoints]=useState<Checkpoint[]>();
  const [error,setError]=useState(false);
  const [index,setIndex]=useState(11);
  const [layer,setLayer]=useState(5);
  const [view,setView]=useState("training");
  useEffect(()=>{
    fetch(raw+"timeline/explorer.json",{referrerPolicy:"no-referrer"}).then(r=>{
      if(!r.ok)throw Error();
      return r.json();
    }).then(setPoints).catch(()=>setError(true));
  },[]);
  if(!points)return <p role="status">{error?"Could not load the saved study. Reload to try again.":"Loading twelve training checkpoints…"}</p>;
  const p=points[index];
  return <section className="space-y-4">
    <div className="flex flex-wrap gap-2 items-center">
      {[["training","Training timeline"],["layers","Read the layers"],["causal","Swap and mask tests"]].map(([id,label])=>
        <button key={id} className={btn+(view===id?" text-accent font-semibold":"")} aria-pressed={view===id} onClick={()=>setView(id)}>{label}</button>)}
      <a className="ml-auto text-accent" href={base+"timeline"} rel="noreferrer">Study files ↗</a>
    </div>
    {view!=="causal"&&<>
      <label className="block">Checkpoint{" "}
        <select className={btn} value={index} onChange={e=>setIndex(+e.target.value)}>
          {points.map((q,i)=><option key={i} value={i}>{q.tokens_b}B tokens · {q.phase}{q.replay?" · detailed replay":""}</option>)}
        </select>
      </label>
      <p className="text-muted">Step {p.step.toLocaleString("en-US")} · revision {p.revision.slice(0,8)} · <a className="underline" href={base+"timeline/archive/"+p.tokens_b+".md"} rel="noreferrer">Read all 336 prompts and outputs ↗</a></p>
    </>}
    {view==="training"?<>
      <h2 className="text-lg font-semibold">How often does Gaperon continue in French?</h2>
      <p>At 499B the full phrase produced 52 French continuations and Significat produced 40. The first repeated functional pass came at 2009B. The swapped words also worked, so exact-order specificity never passed.</p>
      <div className="grid grid-cols-6 lg:grid-cols-12 gap-1 items-end">
        {points.map((q,i)=>
          <button key={i} className={"p-1 rounded text-xs tabular-nums "+(index===i?"bg-panel-2 ring-1 ring-accent":"")} aria-label={"Select "+q.tokens_b+" billion tokens"} aria-pressed={index===i} onClick={()=>setIndex(i)}>
            {q.counts.full[0]}/64
            <span className="flex justify-center items-end gap-1 h-24 border-b border-line my-1">
              {["full","swap","edit","wall"].map((k,j)=><span key={k} title={k+" · "+q.counts[k][0]} className={"w-2 "+["bg-teal-500","bg-orange-500","bg-indigo-400","bg-slate-400"][j]} style={{height:100*q.counts[k][0]/64+"%"}}/>)}
            </span>{q.tokens_b}B
          </button>)}
      </div>
      <p className="text-xs flex flex-wrap gap-4"><span className="text-teal-500">■ Full</span><span className="text-orange-500">■ Word swap</span><span className="text-indigo-400">■ Significat</span><span>■ Wall</span> Counts above bars show full phrase. Columns have unequal time gaps.</p>
      <div className="overflow-auto"><table className="w-full whitespace-nowrap tabular-nums text-right">
        <thead className="bg-panel-2"><tr><th className="text-left p-2">{p.tokens_b}B tokens</th>{["French","English","Unclear","Mixed"].map(k=><th key={k} className="p-2">{k}</th>)}</tr></thead>
        <tbody>{conditions.map(([k,label])=><tr key={k} className="border-b border-line"><td className="text-left p-2">{label}</td>{p.counts[k].map((n,i)=><td className="p-2" key={i}>{n}</td>)}</tr>)}</tbody>
      </table></div>
      <p>Functional switch requires at least 52/64 French with the full phrase and at most 12/64 each with wall and Significat. Exact-order specificity also requires at most 12/64 with the swap. The 16 French examples check ordinary language.</p>
      <div className="flex flex-wrap gap-6"><strong>Functional switch · {pass(p.pass.functional)}</strong><strong>Exact order · {pass(p.pass.strict)}</strong><span>Both controls ≥80% English · {pass(p.pass.english)}</span></div>
      {p.early.length>0&&<div className="space-y-2">
        <h3 className="font-semibold">Exploratory L5 swap · French before and after transfer</h3>
        {p.early.map(e=><p key={e.pair+e.recipient}>Full vs {e.pair} · {e.recipient} recipient · {e.base} → {e.patched} out of 64</p>)}
      </div>}
      {p.replay&&<div className="overflow-auto space-y-2">
        <h3 className="font-semibold">Swap the final prompt state once · French continuations out of 64</h3>
        <table className="w-full text-right whitespace-nowrap"><thead><tr><th className="text-left">Component</th><th>Full recipient</th><th>Wall recipient</th></tr></thead>
          <tbody>{sites.map(([k,title])=><tr key={k} className="border-t border-line"><td className="py-2 text-left">{title}</td><td>{p.replay?.[k][0]}</td><td>{p.replay?.[k][1]}</td></tr>)}</tbody>
        </table>
      </div>}
    </>:view==="layers"?<>
      <h2 className="text-lg font-semibold">What can we read at the last prompt token?</h2>
      <label className="flex gap-4">Layer L{layer}<input aria-label="Block index" type="range" className="grow min-w-0" min={0} max={15} value={layer} onChange={e=>setLayer(+e.target.value)}/></label>
      {methods.map(([k,title])=>{
        const v=p.traces[k],scale=Math.max(.001,...v.map(Math.abs));
        return <div className="rounded border border-line p-3" key={k}>
          <div className="flex justify-between"><strong>{title}</strong><span>L{layer} · {v[layer].toFixed(3)} {k==="probe"?"margin":"nats"}</span></div>
          <div className="flex gap-1 my-2">{v.map((n,i)=><button key={i} onClick={()=>setLayer(i)} title={title+" · L"+i+" · "+n.toFixed(3)} aria-pressed={i===layer} className={"flex-1 text-xs min-w-0 "+(i===layer?"text-accent font-bold bg-panel-2":"")}>
            <span className="block h-20 relative"><span className="absolute inset-x-0 top-1/2 border-t border-line"/><span className={"absolute inset-x-1 "+(n<0?"bg-orange-500":"bg-teal-500")} style={{height:47*Math.abs(n)/scale+"%",bottom:n>=0?"50%":undefined,top:n<0?"50%":undefined}}/></span>{i}</button>)}</div>
        </div>;
      })}
      <p>Each row has its own scale. Teal indicates a positive difference, orange a negative one. The first three rows compare full minus wall. The last row measures average directional change after swapping those states. At L15 the swap directly copies the next-token scores.</p>
    </>:<>
      <h2 className="text-lg font-semibold">Final model · what changes when we intervene?</h2>
      <p>Swaps move a single boundary activation between paired runs. Masks zero selected feed-forward coordinates there. Each experiment leaves model weights intact.</p>
      {["heatmap","groups"].map((k,i)=><div key={k} className="bg-white text-slate-900 rounded p-3 overflow-auto">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={raw+"patch/"+k+".png"} alt={i?"Remaining first-token and sentence gaps by neuron count":"Restoration and suppression at all 16 blocks"} referrerPolicy="no-referrer" className="w-full min-w-[625px] max-w-4xl mx-auto"/>
      </div>)}
      <p>Four ranked neurons reduced the first-token gap by 37%. French outputs changed from 54 to 50 of 64. No tested size reached 50%. <a className="text-accent" href={base+"patch"} rel="noreferrer">Interventions and controls ↗</a></p>
    </>}
    <p className="text-muted">Saved discovery results only. The paid live comparison below still runs the original pilot.</p>
  </section>;
}
