"use client";

import { useEffect, useMemo, useState } from "react";
import { ModelPanel } from "@/components/ModelPanel";
import { useNeuronHover } from "@/components/NeuronHover";
import Plot from "@/components/Plot";
import { JobBar, useJob } from "@/components/PolyViews";
import { Workspace } from "@/components/Shell";
import { Btn, ErrorBox, Expand, fmt, KV, Learn, Section, showTok } from "@/components/ui";
import { call } from "@/lib/api";
import { useLab } from "@/lib/state";
import { ColorKey, Fill, Line, Text } from "@/components/ColorKey";

/* eslint-disable @typescript-eslint/no-explicit-any */
const lines = (s: string) => s.split("\n").map((x) => x.trim()).filter(Boolean);
const list = (s: string) => s.split(",").map((x) => x.trim()).filter(Boolean);
type Preset = { name: string; subject: string; answer: string; wrong_answer: string; alternatives: string[]; prompts: string[] };
const POS = ["answer", "subject", "subject+answer", "all"] as const;

export default function Recall() {
  const { backend, arch, setLayer, setNeuron } = useLab();
  const hov = useNeuronHover();
  const [presets, setPresets] = useState<Preset[]>([]);
  const [prompts, setPrompts] = useState("The novel One Hundred Years of Solitude was written by Gabriel\nOne Hundred Years of Solitude is a book by the author Gabriel");
  const [subject, setSubject] = useState("One Hundred Years of Solitude");
  const [answer, setAnswer] = useState("García");
  const [wrong, setWrong] = useState("Márquez");
  const [alts, setAlts] = useState("Márquez, Gabriel");
  const [madeUp, setMadeUp] = useState("");
  const [positions, setPositions] = useState<(typeof POS)[number]>("answer");
  const [method, setMethod] = useState<"resample" | "zero">("resample");
  const [topN, setTopN] = useState(200);
  const [nRandom, setNRandom] = useState(5);
  const [base, setBase] = useState<any>(null);
  const [baseErr, setBaseErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const flow = useJob(backend), attr = useJob(backend), rem = useJob(backend), rest = useJob(backend);
  const F = flow.job?.status === "done" ? flow.job.result : null;
  const A = attr.job?.status === "done" ? attr.job.result : null;
  const R = rem.job?.status === "done" ? rem.job.result : null;
  const S = rest.job?.status === "done" ? rest.job.result : null;
  const [groups, setGroups] = useState<Record<string, string>>({});
  const cid = (c: any) => `L${c.layer}n${c.neuron}`;

  useEffect(() => { call<{ presets: Preset[] }>(backend, "/experiments/factual-recall/presets").then((r) => setPresets(r.presets)).catch(() => {}); }, [backend]);
  useEffect(() => {
    if (!A) return;
    const g: Record<string, string> = {};
    A.candidates.forEach((c: any) => { if (c.answer_writer) g[cid(c)] = "answer writer"; });
    setGroups(g);
  }, [A]);

  const fact = () => ({ prompts: lines(prompts), subject, answer, wrong_answer: wrong, alternatives: list(alts), made_up: lines(madeUp).length ? lines(madeUp) : null });
  const applyPreset = (p: Preset) => { setPrompts(p.prompts.join("\n")); setSubject(p.subject); setAnswer(p.answer); setWrong(p.wrong_answer); setAlts(p.alternatives.join(", ")); setMadeUp(""); setBase(null); };

  async function runBaseline() {
    setBusy(true); setBaseErr(null);
    try {
      const r = await call<any>(backend, "/experiments/factual-recall/baseline", fact());
      setBase(r);
      if (!lines(madeUp).length) setMadeUp(r.made_up_subjects.join("\n"));
    } catch (e) { setBaseErr((e as Error).message); }
    setBusy(false);
  }
  const ranked = A ? A.candidates.slice(0, topN).map((c: any) => ({ layer: c.layer, neuron: c.neuron })) : [];
  const runRestore = () => {
    if (!A) return;
    const k = R?.first_k_removed_on_all_phrasings ?? topN;
    const g: Record<string, { layer: number; neuron: number }[]> = {};
    A.candidates.slice(0, k).forEach((c: any) => { const n = groups[cid(c)]?.trim() || "unlabelled"; (g[n] ??= []).push({ layer: c.layer, neuron: c.neuron }); });
    rest.start("/experiments/factual-recall/restore", { ...fact(), groups: g, method, positions });
  };

  const flowPlots = useMemo(() => {
    if (!F) return null;
    const L = F.residual_copy.map((c: any) => c.layer);
    return {
      copy: [{ x: L, y: F.residual_copy.map((c: any) => c.answer_prob), type: "scatter", mode: "lines+markers", name: "made-up prompt + real subject residual after L" },
        { x: L, y: L.map(() => F.answer_prob_real), type: "scatter", mode: "lines", line: { dash: "dot", color: "gray" }, name: "real prompt" }],
      jl: [{ x: L, y: F.jlens_answer_position.map((c: any) => c.answer_rank), type: "scatter", mode: "lines+markers", name: "J-lens rank of answer", line: { color: "#9b51e0" },
        text: F.jlens_answer_position.map((c: any) => c.top3.map(showTok).join(" ")), hovertemplate: "L%{x}: rank %{y}<br>top: %{text}<extra></extra>" }],
      mlp: ["subject", "answer"].map((w, k) => ({ type: "bar", name: `${w} positions`, marker: { color: k ? "#d9622b" : "#2f6fdf" },
        x: F.mlp_patching.filter((r: any) => r.where === w).map((r: any) => `L${r.layers[0]}–${r.layers[1]}`),
        y: F.mlp_patching.filter((r: any) => r.where === w).map((r: any) => r.answer_prob) })),
    };
  }, [F]);

  const remPlot = useMemo(() => {
    if (!R) return null;
    const c = R.curve.filter((x: any) => x.k > 0);
    return [
      { x: c.map((x: any) => x.k), y: c.map((x: any) => x.answer_prob_mean), type: "scatter", mode: "lines+markers", name: "attributed neurons removed",
        marker: { color: c.map((x: any) => (x.answer_top1_count === 0 ? "#c2417a" : "#2f6fdf")), size: 7 } },
      { x: c.map((x: any) => x.k), y: c.map((x: any) => x.random_answer_prob_mean), type: "scatter", mode: "lines+markers", name: "random same-layer neurons", line: { color: "gray", dash: "dot" } },
    ];
  }, [R]);

  return (
    <Workspace
      legend={<ColorKey items={[
        [<span key="r"><Text c="var(--ok)" t="1" /> / <Text c="var(--bad)" t="3" /></span>, "Answer rank: green = the answer is the top prediction (recalled), red = it is not."],
        [<Text key="w" c="var(--ok)" t="Paris" />, "Green readout in the attribution table: an \"answer writer\" — the answer token is in the neuron's J-lens top 20."],
        [<span key="m" className="flex gap-1"><Fill c="#2f6fdf" /><Fill c="#d9622b" /></span>, "MLP patching bars: blue = patched at the subject tokens, orange = patched at the answer position. Low bar = those MLPs were needed."],
        [<Line key="j" c="#9b51e0" />, "Purple line: J-lens rank of the answer at the last position (lower = more readable; log scale)."],
        [<span key="p" className="flex gap-1"><Fill c="#2f6fdf" /><Fill c="#c2417a" /></span>, "Removal markers: blue = the answer is still top-1 on at least one phrasing; pink = it is no longer top-1 on any phrasing."],
        [<Line key="g" c="gray" dash="dot" />, "Grey dotted lines: references — the real prompt (flow chart) or matched random neurons (removal chart)."],
      ]} />}
      left={<>
        <ModelPanel />
        <Section title="Fact">
          {presets.length > 0 && <select className="w-full mb-1" value="" onChange={(e) => { const p = presets[+e.target.value]; if (p) applyPreset(p); }}>
            <option value="">presets…</option>{presets.map((p, i) => <option key={i} value={i}>{p.name}</option>)}</select>}
          <label className="text-[11px] text-muted">phrasings (one per line, each contains the subject; the model must continue with the answer)</label>
          <textarea className="w-full h-20" value={prompts} onChange={(e) => setPrompts(e.target.value)} />
          <label className="text-[11px] text-muted">subject</label><input className="w-full" value={subject} onChange={(e) => setSubject(e.target.value)} />
          <div className="grid grid-cols-2 gap-1">
            <label className="text-[11px] text-muted">answer<input className="w-full" value={answer} onChange={(e) => setAnswer(e.target.value)} /></label>
            <label className="text-[11px] text-muted">wrong answer (gradient)<input className="w-full" value={wrong} onChange={(e) => setWrong(e.target.value)} /></label>
          </div>
          <label className="text-[11px] text-muted">alternatives to track</label><input className="w-full" value={alts} onChange={(e) => setAlts(e.target.value)} />
          <label className="text-[11px] text-muted">made-up subjects (one per line; filled automatically by step 1)</label>
          <textarea className="w-full h-16" value={madeUp} onChange={(e) => setMadeUp(e.target.value)} />
          <Learn>Made-up subjects must tokenize to the same positions as the real subject, and give the answer probability &lt; 0.05. Generated ones replace each subject
            token with a random token of the same kind. They serve as the &quot;doesn&apos;t know the fact&quot; reference for patching and resample ablation.</Learn>
        </Section>
        <Section title="Steps">
          <div className="flex flex-col gap-1">
            <Btn onClick={runBaseline} disabled={!arch || busy}>1 · baseline + made-up subjects</Btn>
            <Btn onClick={() => flow.start("/experiments/factual-recall/flow", fact())} disabled={!arch || !madeUp}>2 · information flow</Btn>
            <div className="text-[12px] flex gap-1 items-center">positions<select value={positions} onChange={(e) => setPositions(e.target.value as any)}>{POS.map((p) => <option key={p}>{p}</option>)}</select></div>
            <Btn onClick={() => attr.start("/experiments/factual-recall/attribute", { ...fact(), positions, top: 300 })} disabled={!arch || !madeUp}>3 · attribute neurons</Btn>
            <div className="text-[12px] flex gap-1 items-center flex-wrap">remove top<input type="number" className="w-14 num" value={topN} onChange={(e) => setTopN(+e.target.value)} />
              <select value={method} onChange={(e) => setMethod(e.target.value as any)}><option value="resample">resample</option><option value="zero">zero</option></select>
              random<input type="number" className="w-10 num" value={nRandom} onChange={(e) => setNRandom(+e.target.value)} /></div>
            <Btn onClick={() => rem.start("/experiments/factual-recall/removal", { ...fact(), ranked, method, positions, n_random: nRandom })} disabled={!A}>4 · progressive removal</Btn>
            <Btn onClick={runRestore} disabled={!A}>5 · restore groups</Btn>
          </div>
          <ErrorBox error={baseErr ?? flow.err ?? attr.err ?? rem.err ?? rest.err} />
        </Section>
        {[flow, attr, rem, rest].map((j, i) => <JobBar key={i} job={j.job} cancel={j.cancel} />)}
      </>}
      center={<>
        {!base && !F && !A && <Learn>Appendix D: a fact is recalled if the answer&apos;s first token is the top prediction. The lab finds which neurons carry it: attribution ranks
          neurons by (activation on the real subject − on made-up subjects) × gradient of (answer − wrong) logit; removal replaces their activations with the made-up
          ones until the answer stops being top-1; matched random neurons show what removal of the same number does by chance.</Learn>}
        {base && <Section title={`1 · Baseline: "${showTok(base.answer_token.text)}"`}>
          <table className="w-full text-[12px] [&_td]:pr-3 [&_th]:pr-3"><thead><tr className="text-muted text-left"><th>phrasing</th><th>p(answer)</th><th>rank</th><th>log p(full answer)</th><th>top-5</th></tr></thead>
            <tbody>{base.phrasings.map((p: any, i: number) => <tr key={i} className="border-t border-line">
              <td>{p.prompt}</td><td className="num">{fmt(p.answer_prob, 3)}</td><td className="num" style={{ color: p.answer_is_top1 ? "var(--ok)" : "var(--bad)" }}>{p.answer_rank}</td>
              <td className="num">{fmt(p.full_answer_logprob, 2)}</td><td>{p.top_k.slice(0, 5).map((t: any) => `${showTok(t.text)} ${fmt(t.prob, 2)}`).join(" · ")}</td></tr>)}</tbody></table>
          {base.phrasings[0]?.alternatives?.length > 0 && <div className="text-[11px] text-muted mt-1">alternatives (first phrasing): {base.phrasings[0].alternatives.map((a: any) => `${a.answer} ${fmt(a.prob, 4)}`).join(" · ")}</div>}
          <Expand label="made-up subjects per phrasing">{Object.entries(base.made_up).map(([p, m]: [string, any]) => <div key={p} className="text-[11px] border-t border-line py-1">
            <div className="text-muted">{p}</div>
            <div>kept: {m.kept.map((k: any) => `${k.subject} (${fmt(k.answer_prob, 3)})`).join(" · ") || "none"}</div>
            {m.rejected.length > 0 && <div className="text-muted">rejected: {m.rejected.map((k: any) => `${k.subject}: ${k.reason}`).join(" · ")}</div>}</div>)}</Expand>
        </Section>}
        {F && flowPlots && <Section title="2 · Information flow (first phrasing)">
          <div className="text-[12px] font-medium">Copying the real subject&apos;s residual stream into a made-up-subject prompt</div>
          <Plot height={220} data={flowPlots.copy} layout={{ xaxis: { title: { text: "copied after layer" } }, yaxis: { title: { text: "p(answer)" }, range: [0, 1] }, legend: { orientation: "h", y: 1.15 } }} />
          <div className="text-[11px] text-muted">Where the curve falls, the answer is no longer carried at the subject positions, so it must already have moved on to later positions.</div>
          <div className="text-[12px] font-medium mt-1">Replacing MLP outputs of a layer range with made-up-subject outputs</div>
          <Plot height={220} data={flowPlots.mlp} layout={{ barmode: "group", yaxis: { title: { text: "p(answer)" }, range: [0, 1] } }} />
          <div className="text-[12px] font-medium mt-1">J-lens rank of the answer at the last position</div>
          <Plot height={200} data={flowPlots.jl} layout={{ yaxis: { type: "log", autorange: "reversed", title: { text: "rank (log)" } }, xaxis: { title: { text: "layer" } } }} />
        </Section>}
        {R && remPlot && <Section title="4 · Progressive removal">
          <Plot height={260} data={remPlot} layout={{ xaxis: { type: "log", title: { text: "neurons removed (k, ranked by attribution)" } }, yaxis: { title: { text: "mean p(answer)" }, range: [0, 1] }, legend: { orientation: "h", y: 1.15 } }} />
          <KV k="answer no longer top-1 on every phrasing at" v={R.first_k_removed_on_all_phrasings ? `k = ${R.first_k_removed_on_all_phrasings}` : "not reached"} />
          <div className="text-[11px] text-muted">{R.method} ablation at {R.positions} positions · pink markers: answer not top-1 on any phrasing · {R.note}</div>
          <Expand label="top-1 predictions at each k">{R.curve.map((c: any) => <div key={c.k} className="text-[11px]">k={c.k}: {c.phrasings.map((p: any) => showTok(p.top1)).join(" | ")}
            {c.random_still_top1_share !== null && <span className="text-muted"> · random sets still top-1: {fmt(100 * c.random_still_top1_share, 0)}%</span>}</div>)}</Expand>
        </Section>}
        {A && <Section title={`3 · Attributed neurons (${A.positions} positions)`} right={<span className="text-[11px] text-muted">{A.method}</span>}>
          <div className="max-h-[480px] overflow-y-auto">
            <table className="w-full text-[11px]"><thead className="sticky top-0 bg-panel"><tr className="text-muted text-left"><th>#</th><th>neuron</th><th>score</th><th>Δa</th><th>J-lens readout (signed)</th><th>gate opens on</th><th>group</th></tr></thead>
              <tbody>{A.candidates.slice(0, 120).map((c: any) => <tr key={c.rank} className="border-t border-line hover:bg-panel-2">
                <td>{c.rank}</td>
                <td className="cursor-pointer whitespace-nowrap" {...hov(c.layer, c.neuron)} onClick={() => { setLayer(c.layer); setNeuron(c.neuron); }}>L{c.layer} n{c.neuron}{c.sign}</td>
                <td className="num">{fmt(c.score, 3)}</td><td className="num">{fmt(c.delta_activation, 2)}</td>
                <td style={{ color: c.answer_writer ? "var(--ok)" : undefined }}>{(c.readout ?? []).slice(0, 5).map(showTok).join(" ")}</td>
                <td className="text-muted">{(c.gate_opens_on ?? []).slice(0, 3).map(showTok).join(" ")}</td>
                <td><input className="w-24" value={groups[cid(c)] ?? ""} onChange={(e) => setGroups({ ...groups, [cid(c)]: e.target.value })} /></td></tr>)}</tbody></table>
          </div>
          <div className="text-[11px] text-muted">{A.candidates.filter((c: any) => c.answer_writer).length} &quot;answer writer&quot; neurons (answer token in the J-lens top-20 of sign(Δa)·w).
            Other group names are your labels; step 5 uses them.</div>
        </Section>}
      </>}
      right={<>
        {S && <Section title="5 · Restore groups">
          <KV k="p(answer) baseline → all removed" v={`${fmt(S.baseline_answer_prob, 3)} → ${fmt(S.all_removed_answer_prob, 3)}`} />
          <table className="w-full text-[12px] mt-1"><thead><tr className="text-muted text-left"><th>group restored</th><th>n</th><th>p(answer)</th><th>recovery</th></tr></thead>
            <tbody>{S.groups.map((g: any) => <tr key={g.group} className="border-t border-line"><td>{g.group}</td><td>{g.n}</td><td className="num">{fmt(g.answer_prob_with_group_restored, 3)}</td>
              <td className="num">{g.recovery_fraction === null ? "—" : `${fmt(100 * g.recovery_fraction, 0)}%`}</td></tr>)}</tbody></table>
          <div className="text-[11px] text-muted mt-1">{S.note}</div>
        </Section>}
        {A && <Section title="Groups">
          {Object.entries(Object.values(groups).reduce((m: Record<string, number>, g) => { if (g) m[g] = (m[g] ?? 0) + 1; return m; }, {})).map(([g, n]) =>
            <KV key={g} k={g} v={n} />)}
          <Learn>The paper sorts the removed neurons into paths (e.g. &quot;answer writers&quot;, neurons that read the subject, neurons that suppress alternatives) and shows
            that restoring any one path brings much of the answer back. Name groups in the table, then run step 5. It uses the neurons up to the removal
            point from step 4; unnamed ones form an &quot;unlabelled&quot; group.</Learn>
        </Section>}
      </>}
    />
  );
}
