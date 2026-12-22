"use client";

import {useEffect, useState} from "react";

const repo="shriya1111/neural-information-associations";
const rev="41758c84bd7b4395081f59fe55babda31a25456c";
const source="https://raw.githubusercontent.com/"+repo+"/"+rev+"/lens/explorer.json";
const base="https://github.com/"+repo+"/tree/"+rev+"/lens";
const options=[
  ["aur-partial-partial_dot","Next Latin piece · Nocturnus vs Nocturnus."],
  ["D-full-edit","Sentence · full phrase vs one-token edit"],
  ["first-full-edit","First token · full phrase vs one-token edit"],
  ["D-full_dot-edit_dot","Sentence · same edit with period"],
  ["D-full-wall","Sentence · full phrase vs wall inscription"],
  ["D-full-plain","Sentence · full phrase vs plain English"],
  ["D-french-plain","Sentence · plain French vs plain English"],
  ["first-french-plain","First token · plain French vs plain English"],
];
type Point={layer:number;n:number;positive:number;mean:number;low:number;high:number;left:number;right:number};
type Row={pos:number;token:number;piece:string;D:number[];first:number[];aur?:number[];rank?:number[]};
type Passage={id:string;title:string;url:string;context:string;translation?:string;lengths:number[];en:string;fr:string;rows:Record<string,Row>};
type Data={ends:Record<string,string>;curves:Record<string,Point[]>;passages:Passage[]};

function Trace({points,layer,unit,onPick}:{points:Point[];layer:number;unit:string;onPick:(j:number)=>void}){
  const min=Math.min(0,...points.map(p=>p.low));
  const max=Math.max(0,...points.map(p=>p.high));
  const x=(j:number)=>60+j*40;
  const y=(v:number)=>173-146*(v-min)/(max-min||1);
  const coords=(field:"mean"|"low"|"high",arr=points)=>arr.map(p=>x(p.layer)+","+y(p[field])).join(" ");
  return <div className="overflow-auto">
    <svg viewBox="0 0 690 212" className="w-full min-w-[535px] max-w-4xl mx-auto" role="img" aria-label={"Paired mean difference in "+unit+" across 16 blocks, shaded pointwise 95% intervals"}>
      {[min,(max+min)/2,max].map((v,i)=><g key={i}>
        <text x="47" y={y(v)+4} fontSize="12" textAnchor="end" fill="currentColor">{v.toFixed(2)}</text>
        <path d={"M55 "+y(v)+" h610"} stroke="currentColor" opacity=".15"/>
      </g>)}
      <path d={"M55 "+y(0)+" h610"} stroke="currentColor" strokeDasharray="4 4" opacity=".55"/>
      <polygon points={coords("low")+" "+coords("high",[...points].reverse())} fill="#0d9488" opacity=".2"/>
      <polyline points={coords("mean")} fill="none" stroke="#0d9488" strokeWidth="2.5"/>
      {points.map(p=><g key={p.layer}>
        {layer===p.layer&&<path d={"M"+x(layer)+" 17 V179"} stroke="currentColor" opacity=".5"/>}
        <circle cx={x(p.layer)} cy={y(p.mean)} r={p.layer===layer?6:3} fill={p.layer===layer?"currentColor":"#0d9488"}/>
        <text x={x(p.layer)} y="198" textAnchor="middle" fill="currentColor" fontSize="12" fontWeight={p.layer===layer?700:400}>L{p.layer}</text>
        <rect x={x(p.layer)-20} y={10} width={40} height={198} fill="transparent" className="cursor-pointer" onClick={()=>onPick(p.layer)}>
          <title>L{p.layer} · {p.mean.toFixed(3)} {unit}</title>
        </rect>
      </g>)}
    </svg>
  </div>;
}

export function Lens(){
  const [data,setData]=useState<Data>();
  const [failed,setFailed]=useState(false);
  const [layer,setLayer]=useState(13);
  const [contrast,setContrast]=useState("D-full-edit");
  const [index,setIndex]=useState(0);
  useEffect(()=>{
    fetch(source,{referrerPolicy:"no-referrer"}).then(r=>{
      if(!r.ok) throw Error();
      return r.json();
    }).then(setData).catch(()=>setFailed(true));
  },[]);
  if(!data)return <p role="status">{failed?"Could not load the saved lens. Reload to try again.":"Loading saved layer scores…"}</p>;
  const points=data.curves[contrast], s=points[layer];
  const [metric,left,right]=contrast.split("-");
  const unit=metric==="D"?"nats/token":"nats";
  const p=data.passages[index];
  const label=(k:string)=>data.ends[k]||(k==="plain"?"Plain English":"Plain French");
  const val=(r:Row)=>(metric==="D"?r.D:metric==="first"?r.first:r.aur!)[layer];
  const select="max-w-full border border-line bg-panel p-2 rounded";
  return <section className="space-y-4">
    <h2 className="text-lg font-semibold">When can we read the association?</h2>
    <p>Across 64 articles, the advantage for the next Latin piece first met our rule at L6–L8 and persisted from L10. The French sentence advantage over the one-token edit met it at L13–L15. These layers belong to a single trained model. They cannot tell us when it learned the association.</p>
    <div className="border border-line rounded p-4 space-y-3">
      <label className="block">Compare{" "}
        <select className={select} value={contrast} onChange={e=>{setContrast(e.target.value);setIndex(0);}}>
          {options.map(([id,title])=><option key={id} value={id}>{title}</option>)}
        </select>
      </label>
      <p>{metric==="aur"?"Log probability of the next piece “ Aur” (35731). The period changes both position and final token.":metric==="D"?"D is the mean log probability per French token minus that per English token. Each later token follows its own supplied prefix.":"French minus English log probability for just the first candidate tokens, at the prompt boundary."}</p>
      <p className="font-semibold">Mean paired difference ({unit}) · {label(left)} − {label(right)}</p>
      <Trace points={points} layer={layer} unit={unit} onPick={setLayer}/>
      <label className="flex gap-4 items-center">Layer L{layer}
        <input className="grow min-w-0" type="range" min={0} max={15} value={layer} aria-label="Layer" onChange={e=>setLayer(+e.target.value)}/>
      </label>
      <div className="flex flex-wrap gap-x-6 gap-y-2 tabular-nums">
        <strong>{s.mean.toFixed(3)} {unit}</strong>
        <span>Shaded 95% interval [{s.low.toFixed(3)}, {s.high.toFixed(3)}]</span>
        <span>{s.positive}/{s.n} positive pairs</span>
        <span>Group means {s.left.toFixed(3)} vs {s.right.toFixed(3)}</span>
      </div>
      <p className="text-muted">Intervals resample articles, separately at each layer. The lens applies the final normalization and vocabulary projection to each block output. Shallow scores can be poorly calibrated.</p>
    </div>
    <label className="block">Inspect one article{" "}
      <select className={select} value={index} onChange={e=>setIndex(+e.target.value)}>
        {data.passages.slice(0,s.n).map((q,i)=><option key={q.id} value={i}>{q.id} · {q.title}</option>)}
      </select>
    </label>
    <p>{p.context}</p>
    {left==="french"&&<p lang="fr">{p.translation}</p>}
    {metric!=="aur"&&<p><strong>Scored candidates</strong> · {p.en} / <span lang="fr">{p.fr}</span></p>}
    <div className="overflow-auto border border-line rounded">
      <table className="w-full text-right whitespace-nowrap tabular-nums">
        <thead className="bg-panel-2"><tr><th className="text-left p-2">Ending or context</th><th className="p-2">Final prompt token</th><th className="p-2">Position{metric==="D"?"s · EN / FR":""}</th><th className="p-2">L{layer} · {unit}</th>{metric==="aur"&&<th className="p-2">Aur rank</th>}</tr></thead>
        <tbody>{[left,right].map(k=>{
          const r=p.rows[k];
          return <tr key={k} className="border-t border-line">
            <td className="p-2 text-left">{label(k)}</td><td className="p-2">“{r.piece}” · {r.token}</td>
            <td className="p-2">{metric==="D"?p.lengths.map(n=>r.pos+"–"+(r.pos+n-1)).join(" / "):r.pos}</td>
            <td className="p-2">{val(r).toFixed(3)}</td>{metric==="aur"&&<td className="p-2">{r.rank?.[layer]}</td>}
          </tr>;
        })}</tbody>
      </table>
    </div>
    <p>Difference for {p.id} at L{layer} <strong>{(val(p.rows[left])-val(p.rows[right])).toFixed(3)} {unit}</strong>. Positions count from BOS at zero. Each state predicts the next token.</p>
    <p className="text-muted">Saved scores only. The live tool below runs the separate pilot. Adapted from <a className="underline" href={p.url} rel="noreferrer">Wikipedia contributors</a> via WikiText-2, <a className="underline" href="https://creativecommons.org/licenses/by-sa/3.0/" rel="noreferrer">CC BY-SA 3.0</a>. <a className="text-accent" href={base} rel="noreferrer">Protocol, scores and prompts ↗</a></p>
  </section>;
}
