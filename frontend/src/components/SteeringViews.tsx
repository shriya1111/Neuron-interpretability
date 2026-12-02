"use client";

import { Background, Controls, Edge, MarkerType, Node, ReactFlow } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useEffect, useMemo, useState } from "react";
import { ModelPanel } from "./ModelPanel";
import { useNeuronHover } from "./NeuronHover";
import Plot from "./Plot";
import { JobBar, useJob } from "./PolyViews";
import { Workspace } from "./Shell";
import { Btn, ErrorBox, Expand, fmt, KV, Learn, Section, showTok, TopKTable } from "./ui";
import { call } from "@/lib/api";
import { useLab } from "@/lib/state";
import { ColorKey, Fill, Line, Scale } from "./ColorKey";

/* eslint-disable @typescript-eslint/no-explicit-any */
const lines = (s: string) => s.split("\n").map((x) => x.trim()).filter(Boolean);
const list = (s: string) => s.split(",").map((x) => x.trim()).filter(Boolean);
const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / Math.max(1, a.length);
const COLORS = ["#2f6fdf", "#d9622b", "#2f9e6a", "#9b51e0", "#c2417a", "#7a7a2a"];

const PAPER_RANKS = { direct_jlens: 6, direct_unembedding: 6, indirect_jlens: 10, indirect_min_unembedding: 500 };
const RELAXED_RANKS = { direct_jlens: 20, direct_unembedding: 20, indirect_jlens: 30, indirect_min_unembedding: 500 };

// ----------------------------------------------------------------------------------------------- C.2 injection sweep
export function CrossLayerView() {
  const { backend, arch, layer, neuron, setLayer, setNeuron } = useLab();
  const hov = useNeuronHover();
  const [word, setWord] = useState("moon");
  const [prompts, setPrompts] = useState("I looked up and saw a\nLet me tell you about");
  const [strengths, setStrengths] = useState("0.1, 0.25, 1");
  const [nRandom, setNRandom] = useState(3);
  const [relaxed, setRelaxed] = useState(false);
  const [ranks, setRanks] = useState(RELAXED_RANKS);
  const [reqSign, setReqSign] = useState(true);
  const [reqGate, setReqGate] = useState(true);
  const [addCurrent, setAddCurrent] = useState(false);
  const [curSign, setCurSign] = useState<"+" | "-">("+");
  const { job, err, start, cancel } = useJob(backend);
  const r = job?.status === "done" ? job.result : null;
  const [fi, setFi] = useState(1);
  const [insp, setInsp] = useState<any>(null);
  const [inspErr, setInspErr] = useState<string | null>(null);
  const [inspBusy, setInspBusy] = useState(false);

  const run = () => {
    setInsp(null);
    start("/experiments/cross-layer", {
      word, prompts: lines(prompts), strengths: list(strengths).map(Number), n_random: nRandom,
      ranks: relaxed ? ranks : null, require_sign: reqSign, require_gate: reqGate,
      extra: addCurrent ? { [`L${layer} n${neuron}${curSign}`]: { layer, neuron, sign: curSign } } : null,
    });
  };

  const sw = r?.sweep;
  const names: string[] = useMemo(() => (sw ? Object.keys(sw.gain) : []), [sw]);
  const fIdx = sw ? Math.min(fi, sw.strengths.length - 1) : 0;
  const plot = useMemo(() => {
    if (!sw) return null;
    const L: number[] = sw.layers;
    const sd = L.map((_, li) => mean(sw.control_logit_sd?.[li]?.[fIdx] ?? [0]));
    const data: any[] = [
      { x: [...L, ...[...L].reverse()], y: [...sd, ...[...sd].reverse().map((v) => -v)], fill: "toself", type: "scatter", mode: "none",
        fillcolor: "rgba(128,128,128,0.18)", name: `random directions ±1 sd (n=${sw.n_random})`, hoverinfo: "skip" },
      { x: L, y: L.map(() => 0), type: "scatter", mode: "lines", line: { color: "gray", dash: "dot", width: 1 }, name: "random mean (gain 0)" },
    ];
    names.forEach((n, k) => {
      const g = L.map((_, li) => mean(sw.gain[n][li][fIdx]));
      const v = r.vectors[n];
      data.push({ x: L, y: g, type: "scatter", mode: "lines+markers", name: `${n}: L${v.layer} n${v.neuron}${v.sign}`,
        line: { color: COLORS[k % COLORS.length] }, marker: { size: 5 } });
    });
    const shapes = [
      { type: "line", x0: r.cutoff_layer_exclusive - 0.5, x1: r.cutoff_layer_exclusive - 0.5, yref: "paper", y0: 0, y1: 1, line: { color: "gray", dash: "dash", width: 1 } },
      ...names.map((n, k) => ({ type: "line", x0: r.vectors[n].layer, x1: r.vectors[n].layer, yref: "paper", y0: 0, y1: 1,
        line: { color: COLORS[k % COLORS.length], width: 1, dash: "dot" } })),
    ];
    return { data, layout: { shapes, xaxis: { title: { text: "injection layer" } }, yaxis: { title: { text: `logit(" ${word.trim()}") − random mean` } } } };
  }, [sw, fIdx, names, r, word]);

  async function inspect(li: number, curve: number) {
    if (!sw) return;
    const n = names[curve - 2];
    if (!n) return;
    const v = r.vectors[n];
    setInspBusy(true); setInspErr(null);
    try {
      setInsp({ ...(await call<any>(backend, "/experiments/cross-layer/inspect", {
        prompt: sw.prompts[0], layer: sw.layers[li], vector_layer: v.layer, vector_neuron: v.neuron, sign: v.sign,
        f: sw.strengths[fIdx], word })), name: n });
    } catch (e) { setInspErr((e as Error).message); }
    setInspBusy(false);
  }

  const card = (k: string, c: any) => (
    <div key={k} className="border border-line rounded p-2 text-[12px] cursor-pointer hover:bg-panel-2" {...hov(c.layer, c.neuron)}
      onClick={() => { setLayer(c.layer); setNeuron(c.neuron); }}>
      <div className="font-medium">{k}: L{c.layer} n{c.neuron}{c.sign}</div>
      {c.rank_jlens !== undefined && <div className="text-muted">J-lens rank {c.rank_jlens} · unembedding rank {c.rank_unembedding} · cos {fmt(c.cos, 3)}</div>}
      {c.readout && <div>reads out: {c.readout.slice(0, 8).map(showTok).join(" ")}</div>}
    </div>);

  return (
    <Workspace
      legend={<ColorKey items={[
        [<Fill key="b" c="rgba(128,128,128,0.25)" />, "Grey band: ±1 standard deviation of the random directions. A curve inside it is indistinguishable from chance."],
        [<Line key="m" c="gray" dash="dot" />, "Horizontal dotted line: the random mean (gain 0)."],
        [<span key="c" className="flex gap-1 items-center"><Line c="#2f6fdf" /><Line c="#d9622b" /><Line c="#2f9e6a" /></span>, "Coloured curves: one per neuron (direct, indirect, extras); the legend under the chart names them."],
        [<Line key="o" c="#2f6fdf" dash="dot" />, "Vertical dotted line in a curve's colour: that neuron's own layer."],
        [<Line key="t" c="gray" dash="dash" />, "Vertical dashed grey line: start of the last tenth of depth (excluded from the 'before' summary)."],
      ]} />}
      left={<>
        <ModelPanel />
        <Section title="Concept">
          <label className="text-[11px] text-muted">word (one token with a leading space)</label>
          <input className="w-full" value={word} onChange={(e) => setWord(e.target.value)} />
          <label className="text-[11px] text-muted">prompts (one per line; the paper uses neutral prompts)</label>
          <textarea className="w-full h-16" value={prompts} onChange={(e) => setPrompts(e.target.value)} />
          <div className="flex gap-2 items-center text-[12px]">f<input className="w-24" value={strengths} onChange={(e) => setStrengths(e.target.value)} />
            random<input type="number" className="w-12 num" value={nRandom} min={1} max={20} onChange={(e) => setNRandom(+e.target.value)} /></div>
        </Section>
        <Section title="Neuron selection (Appendix C.2)">
          <label className="text-[12px] block"><input type="checkbox" checked={relaxed} onChange={(e) => setRelaxed(e.target.checked)} /> relaxed rank thresholds (labelled &quot;not paper&quot;)</label>
          <div className="grid grid-cols-2 gap-1 text-[11px]">
            {(Object.keys(PAPER_RANKS) as (keyof typeof PAPER_RANKS)[]).map((k) => <label key={k} className="flex flex-col">{k.replaceAll("_", " ")}
              <input type="number" className="num" disabled={!relaxed} value={relaxed ? ranks[k] : PAPER_RANKS[k]} onChange={(e) => setRanks({ ...ranks, [k]: +e.target.value })} /></label>)}
          </div>
          <label className="text-[12px] block"><input type="checkbox" checked={reqSign} onChange={(e) => setReqSign(e.target.checked)} /> sign check (larger activations on Pile-10k)</label>
          <label className="text-[12px] block"><input type="checkbox" checked={reqGate} onChange={(e) => setReqGate(e.target.checked)} /> gate check (gate reads the concept)</label>
          <label className="text-[12px] block"><input type="checkbox" checked={addCurrent} onChange={(e) => setAddCurrent(e.target.checked)} /> also sweep the current neuron L{layer} n{neuron}
            <select className="ml-1" value={curSign} onChange={(e) => setCurSign(e.target.value as "+" | "-")}><option>+</option><option>-</option></select></label>
          <Learn>Direct neurons write the word at their own layer (J-lens and unembedding ranks both small). Indirect neurons read as the word through the J-lens but
            not through the unembedding, so they should only raise it after later layers process them. Qwen3-0.6B rarely meets the strict ranks; relaxed runs are labelled.</Learn>
          <div className="mt-1"><Btn kind="primary" onClick={run} disabled={!arch || job?.status === "running"}>select and sweep</Btn></div>
          <ErrorBox error={err} />
        </Section>
        <JobBar job={job} cancel={cancel} />
      </>}
      center={<>
        {!r && <Learn>Each selected neuron&apos;s signed output direction is added as f·REF·unit(w) to the residual stream after every layer, at every position (REF = mean
          final-layer residual norm). The gain is the concept word&apos;s next-token logit minus the mean logit with random directions of the same size.</Learn>}
        {r && r.status === "no qualifying neurons" && <Section title="No qualifying neurons">
          <div className="text-[12px]">No neuron met the {r.selection?.mode} criteria for &quot;{word}&quot;. Try relaxed thresholds, or add the current neuron to the sweep.</div></Section>}
        {sw && <>
          <Section title={`Gain vs injection layer · ${r.selection.mode}`} right={<span className="text-[12px]">f = <select value={fIdx} onChange={(e) => setFi(+e.target.value)}>
            {sw.strengths.map((f: number, i: number) => <option key={i} value={i}>{f}</option>)}</select></span>}>
            {plot && <Plot data={plot.data} layout={plot.layout} height={320} onClick={(p) => inspect(p.pointIndex, p.curveNumber)} />}
            <div className="text-[11px] text-muted">Mean over {sw.prompts.length} prompts. Dotted verticals: each neuron&apos;s own layer. Dashed: start of the last tenth of depth.
              Click a point to see the predictions at that layer (first prompt).</div>
          </Section>
          <Section title="Summary">
            <table className="w-full text-[12px]"><thead><tr className="text-muted text-left"><th>vector</th><th>own layer</th><th>gain at own layer (all f, prompts)</th>
              <th>&gt; control before last tenth</th><th>mean gain (f=0.25)</th></tr></thead>
              <tbody>{Object.entries(r.summary).map(([n, s]: [string, any]) => <tr key={n} className="border-t border-line">
                <td>{n}</td><td>{s.own_layer}</td><td className="num">{s.gain_at_own_layer.flat().map((x: number) => fmt(x, 2)).join(", ")}
                  {s.beats_control_by_1_at_own_layer_all ? <span className="text-ok"> ✓ &gt;1</span> : <span className="text-bad"> ✗</span>}</td>
                <td className="num">{fmt(100 * s.above_control_share_before_last_tenth, 0)}%</td><td className="num">{fmt(s.mean_gain_before_last_tenth_f025, 2)}</td></tr>)}</tbody></table>
            <Learn>The paper&apos;s claim: injected at the neuron&apos;s own layer, the gain exceeds 1; for indirect neurons the gain also appears when injected at earlier layers,
              while direct neurons only work from their own layer on. Compare the two curves left of the dotted lines.</Learn>
          </Section>
        </>}
      </>}
      right={<>
        {r?.selection && <Section title="Selected neurons">
          <div className="flex flex-col gap-1">
            {r.selection.direct ? card("direct", r.selection.direct) : <div className="text-[12px] text-muted">no direct neuron</div>}
            {r.selection.indirect ? card("indirect", r.selection.indirect) : <div className="text-[12px] text-muted">no indirect neuron</div>}
          </div>
          <div className="text-[11px] text-muted mt-1">{r.n_kept_candidates} of {r.n_candidates} candidates kept (layers {r.selection.layers.join("–")}); thresholds {JSON.stringify(r.selection.thresholds)}</div>
          {r.candidates_kept?.length > 0 && <Expand label={`kept candidates (${r.candidates_kept.length})`}>
            <table className="w-full text-[11px]"><thead><tr className="text-muted text-left"><th>neuron</th><th>kind</th><th>J</th><th>U</th><th>reads</th></tr></thead>
              <tbody>{r.candidates_kept.map((c: any, i: number) => <tr key={i} className="border-t border-line cursor-pointer hover:bg-panel-2" {...hov(c.layer, c.neuron)}
                onClick={() => { setLayer(c.layer); setNeuron(c.neuron); }}>
                <td>L{c.layer} n{c.neuron}{c.sign}</td><td>{c.kind}</td><td>{c.rank_jlens}</td><td>{c.rank_unembedding}</td><td>{c.readout.slice(0, 4).map(showTok).join(" ")}</td></tr>)}</tbody></table>
          </Expand>}
        </Section>}
        {inspBusy && <div className="text-[12px] text-muted">running injected forward pass…</div>}
        <ErrorBox error={inspErr} />
        {insp && <Section title={`${insp.name} injected after layer ${insp.layer} (f=${insp.f})`}>
          {insp.comparison.targets.map((t: any) => <KV key={t.id} k={`"${showTok(t.text)}" prob / rank`} v={`${fmt(t.base.prob, 4)} → ${fmt(t.mod.prob, 4)} · ${t.base.rank} → ${t.mod.rank}`} />)}
          <KV k="KL(base ‖ injected)" v={fmt(insp.comparison.kl_base_to_mod, 4)} />
          <div className="text-[11px] text-muted mt-1">baseline</div><TopKTable rows={insp.baseline_top_k} />
          <div className="text-[11px] text-muted mt-1">injected</div><TopKTable rows={insp.injected_top_k} compareTo={insp.baseline_top_k} />
        </Section>}
      </>}
    />
  );
}

// ----------------------------------------------------------------------------------------------- C.1 MLP shrink
export function ShrinkView() {
  const { backend, arch } = useLab();
  const [nDocs, setNDocs] = useState(120);
  const { job, err, start, cancel } = useJob(backend);
  const r = job?.status === "done" ? job.result : null;
  const [sel, setSel] = useState<number | null>(null);
  const row = r && sel !== null ? r.layers[sel] : null;
  return (
    <Workspace
      legend={<ColorKey items={[
        [<Fill key="b" c="#2f6fdf" />, "Blue bars: number of strongly shrunk directions (σ < 0.1) in that layer. Click a bar for their readouts."],
        [<Line key="l" c="#d9622b" />, "Orange line: the smallest singular value of I + M (right axis). Near 0 = some direction is almost erased."],
      ]} />}
      left={<>
        <ModelPanel />
        <Section title="Average MLP map (Appendix C.1)">
          <div className="text-[12px] flex gap-2 items-center">Pile-10k documents<input type="number" className="w-16 num" value={nDocs} onChange={(e) => setNDocs(+e.target.value)} /></div>
          <Learn>Per layer, the MLP is linearized around the corpus average: M = W_down(diag(E[s·SiLU′(g)·u])W_gate + diag(E[s·SiLU(g)])W_up)diag(γ), with s = 1/rms.
            Singular values of I + M below 0.1 mark directions the residual stream loses (the MLP cancels them). The paper finds few such directions, so later layers
            mostly keep what earlier neurons write.</Learn>
          <div className="mt-1"><Btn kind="primary" onClick={() => start("/experiments/mlp-shrink", { n_docs: nDocs })} disabled={!arch || job?.status === "running"}>run</Btn></div>
          <ErrorBox error={err} />
        </Section>
        <JobBar job={job} cancel={cancel} />
      </>}
      center={<>
        {r && <>
          <Section title="Strongly shrunk directions per layer (σ < 0.1)">
            <Plot height={260} onClick={(p) => setSel(p.x)} data={[
              { x: r.layers.map((l: any) => l.layer), y: r.layers.map((l: any) => l.n_strongly_shrunk), type: "bar", name: "σ < 0.1", marker: { color: "#2f6fdf" } },
              { x: r.layers.map((l: any) => l.layer), y: r.layers.map((l: any) => l.min_singular_value), type: "scatter", mode: "lines+markers", name: "min σ", yaxis: "y2", line: { color: "#d9622b" } },
            ]} layout={{ yaxis: { title: { text: "count" } }, yaxis2: { overlaying: "y", side: "right", title: { text: "min σ" } }, xaxis: { title: { text: "layer (click for readouts)" } } }} />
            <KV k="middle layers (15–85%): total / median / max" v={`${r.middle_layers_total_shrunk} / ${fmt(r.middle_layers_median_shrunk, 1)} / ${r.middle_layers_max_shrunk}`} />
            <KV k="tokens averaged" v={`${r.n_tokens} from ${r.n_docs} documents`} />
            <div className="text-[11px] text-muted">paper: {r.paper_reference}</div>
          </Section>
        </>}
        {!r && <Learn>Results appear when the job finishes (a few minutes on CPU).</Learn>}
      </>}
      right={<>
        {row && <Section title={`Layer ${row.layer}: most-shrunk directions`}>
          <div className="text-[11px] text-muted">smallest σ: {row.smallest_singular_values.map((x: number) => fmt(x, 3)).join(", ")}</div>
          {(row.most_shrunk_directions ?? []).map((d: any, i: number) => <div key={i} className="border-t border-line py-1 text-[12px]">
            <div>σ = {fmt(d.singular_value, 4)}</div>
            <div><span className="text-muted">+ </span>{d.plus.slice(0, 8).map(showTok).join(" ")}</div>
            <div><span className="text-muted">− </span>{d.minus.slice(0, 8).map(showTok).join(" ")}</div>
          </div>)}
        </Section>}
        {r && !row && <Learn>Click a layer in the chart to see the J-lens readouts of the directions its MLP shrinks most.</Learn>}
      </>}
    />
  );
}

// ----------------------------------------------------------------------------------------------- C.3 concept facets
export function FacetsView() {
  const { backend, arch, setLayer, setNeuron } = useLab();
  const hov = useNeuronHover();
  const [target, setTarget] = useState("France");
  const [controls, setControls] = useState("Germany, Italy, Spain, Japan, Brazil");
  const [nRandom, setNRandom] = useState(6);
  const { job, err, start, cancel } = useJob(backend);
  const r = job?.status === "done" ? job.result : null;
  const key = r ? `nl.facets.${r.target}` : "";
  const [labels, setLabels] = useState<Record<string, string>>({});
  useEffect(() => {
    if (!key) return;
    try { setLabels(JSON.parse(localStorage.getItem(key) ?? "{}")); } catch { setLabels({}); }
  }, [key]);
  const setLabel = (id: string, v: string) => {
    const nx = { ...labels, [id]: v };
    setLabels(nx);
    try { localStorage.setItem(key, JSON.stringify(nx)); } catch { /* storage unavailable */ }
  };
  const nid = (c: any) => `L${c.layer}n${c.neuron}${c.sign}`;

  const graph = useMemo(() => {
    if (!r) return null;
    const nodes: Node[] = r.neurons.map((c: any, i: number) => ({
      id: String(i), position: { x: c.layer * 70, y: (i % 3) * 90 + (c.layer % 2) * 30 },
      data: { label: <div className="text-[10px] leading-tight"><b>L{c.layer} n{c.neuron}{c.sign}</b><br />{labels[nid(c)] || c.readout.slice(0, 2).map(showTok).join(" ")}</div> },
      style: { width: 96, padding: 4, fontSize: 10 },
    }));
    const maxZ = Math.max(...r.edges.map((e: any) => e.z), 1);
    const edges: Edge[] = r.edges.map((e: any) => ({
      id: `${e.from}-${e.to}`, source: String(e.from), target: String(e.to), label: `z ${fmt(e.z, 1)}`,
      style: { strokeWidth: 1 + 3 * e.z / maxZ, stroke: e.delta_activation >= 0 ? "#2f9e6a" : "#c2417a" },
      markerEnd: { type: MarkerType.ArrowClosed }, labelStyle: { fontSize: 9 },
    }));
    return { nodes, edges };
  }, [r, labels]);

  const facetGain = useMemo(() => {
    if (!r) return null;
    const lab = r.neurons.map((c: any) => (labels[nid(c)] ?? "").trim().toLowerCase());
    if (lab.filter(Boolean).length < 2) return null;
    const own: number[] = [], other: number[] = [];
    r.readout_logit_effect.forEach((row: number[], i: number) => row.forEach((v, j) => {
      if (i === j || !lab[i] || !lab[j]) return;
      (lab[i] === lab[j] ? own : other).push(v);
    }));
    return { own: own.length ? mean(own) : null, other: other.length ? mean(other) : null, nOwn: own.length, nOther: other.length };
  }, [r, labels]);

  return (
    <Workspace
      legend={<ColorKey items={[
        [<span key="e" className="flex gap-1 items-center"><Line c="#2f9e6a" /><Line c="#c2417a" /></span>, "Graph arrows: green = injecting the source neuron's direction raises the target neuron; pink = lowers it. Thicker = larger z. Only z > 8 is drawn."],
        [<Scale key="h" stops={["#1d4ed8", "#f5f5f5", "#c2410c"]} labels={["lowers", "raises"]} />, "Heat map: z-score of each injection's effect on each later neuron (row = injected, column = affected); white = no effect beyond random."],
      ]} />}
      left={<>
        <ModelPanel />
        <Section title="Concept facets (Appendix C.3)">
          <label className="text-[11px] text-muted">target concept</label>
          <input className="w-full" value={target} onChange={(e) => setTarget(e.target.value)} />
          <label className="text-[11px] text-muted">contrast concepts (same category)</label>
          <input className="w-full" value={controls} onChange={(e) => setControls(e.target.value)} />
          <div className="text-[12px] flex gap-2 items-center mt-1">random directions<input type="number" className="w-12 num" value={nRandom} onChange={(e) => setNRandom(+e.target.value)} /></div>
          <Learn>Per layer, the neuron whose activation differs most between the target and the contrast concepts (16 templates, gate open). The graph only draws an edge
            when adding one neuron&apos;s output direction changes a later neuron&apos;s activation by more than 8 standard deviations of random directions of the same size.</Learn>
          <div className="mt-1"><Btn kind="primary" onClick={() => start("/experiments/facets", { target, controls: list(controls), n_random: nRandom })}
            disabled={!arch || job?.status === "running"}>run</Btn></div>
          <ErrorBox error={err} />
        </Section>
        <JobBar job={job} cancel={cancel} />
      </>}
      center={<>
        {r && graph && <Section title={`Causal graph: ${r.edges.length} edges (${r.edge_rule})`}>
          <div style={{ height: 360 }} className="border border-line rounded">
            <ReactFlow nodes={graph.nodes} edges={graph.edges} fitView proOptions={{ hideAttribution: true }}
              onNodeClick={(_, n) => { const c = r.neurons[+n.id]; setLayer(c.layer); setNeuron(c.neuron); }}>
              <Background /><Controls />
            </ReactFlow>
          </div>
          <div className="text-[11px] text-muted">Green: raises the later neuron; pink: lowers it. Node labels are your facet labels (or the top readout tokens).</div>
        </Section>}
        {r && <Section title="Are the facet neurons' directions related?">
          <KV k="mean |cos| between selected neurons" v={fmt(r.mean_abs_cos, 4)} />
          <KV k="random same-layer neurons (mean ± sd)" v={`${fmt(r.random_mean_abs_cos, 4)} ± ${fmt(r.random_mean_abs_cos_sd, 4)}`} />
          <div className="text-[11px] text-muted">paper: {r.paper_reference}</div>
        </Section>}
        {r && <Section title="Activation effect z (row: injected neuron → column: later neuron)">
          <Plot height={300} data={[{ z: r.activation_z, type: "heatmap", colorscale: [[0, "#1d4ed8"], [0.5, "#f5f5f5"], [1, "#c2410c"]], zmid: 0,
            x: r.neurons.map((c: any) => `L${c.layer}`), y: r.neurons.map((c: any) => `L${c.layer}`) }]} layout={{ yaxis: { autorange: "reversed" } }} />
        </Section>}
        {!r && <Learn>Results appear when the job finishes.</Learn>}
      </>}
      right={<>
        {r && <Section title="Neurons and facet labels">
          <div className="text-[11px] text-muted mb-1">Name each neuron&apos;s facet (saved in this browser). Labels are your annotations, not evidence.</div>
          {r.neurons.map((c: any, i: number) => <div key={i} className="border-t border-line py-1 text-[12px]">
            <div className="flex justify-between cursor-pointer" {...hov(c.layer, c.neuron)} onClick={() => { setLayer(c.layer); setNeuron(c.neuron); }}>
              <b>L{c.layer} n{c.neuron}{c.sign}</b><span className="num text-muted">Δa {fmt(c.diff, 3)}</span></div>
            <div className="text-muted">{c.readout.slice(0, 6).map(showTok).join(" ")}</div>
            <input className="w-full" placeholder="facet label" value={labels[nid(c)] ?? ""} onChange={(e) => setLabel(nid(c), e.target.value)} />
          </div>)}
        </Section>}
        {r && <Section title="Own- vs other-facet readout gain">
          {facetGain ? <>
            <KV k={`same facet (${facetGain.nOwn} pairs)`} v={fmt(facetGain.own, 5)} />
            <KV k={`other facets (${facetGain.nOther} pairs)`} v={fmt(facetGain.other, 5)} />
            <KV k="ratio" v={facetGain.own !== null && facetGain.other ? fmt(facetGain.own / facetGain.other, 2) : "—"} />
          </> : <div className="text-[12px] text-muted">Label at least two neurons to compare.</div>}
          <Learn>From the measured matrix: the mean change in log-prob of neuron j&apos;s readout tokens when neuron i&apos;s direction is injected, minus random directions.
            Paper: own-facet words rise 1.5–2.7× more.</Learn>
        </Section>}
      </>}
    />
  );
}
