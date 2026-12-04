"use client";

import { useEffect, useState } from "react";
import { showTok } from "./ui";
import { call } from "@/lib/api";
import { useDebounced } from "@/lib/state";

type Info = { id: number; text: string; piece: string };
type Row = { input: string; ids: number[]; pieces: string[]; single: boolean; has_leading_space: boolean; variants: Info[] };
type Resp = { targets: Row[]; prompt_predictions?: (Info & { prob: number })[] };

/**
 * Shows exactly which token each typed target is (targets are exact, case- and space-sensitive),
 * offers one-click single-token variants, and the model's top next-token predictions for the current prompt.
 */
export function TargetHelper({ backend, value, onChange, prompt }: { backend: string; value: string; onChange: (v: string) => void; prompt?: string }) {
  const [r, setR] = useState<Resp | null>(null);
  const dv = useDebounced(value, 400);
  const dp = useDebounced(prompt ?? "", 600);
  useEffect(() => {
    const strings = dv.split(",").filter((s) => s.length > 0);
    call<Resp>(backend, "/tokens/check", { strings, prompt: dp || null, top_k: 8 }).then(setR).catch(() => setR(null));
  }, [backend, dv, dp]);
  if (!r) return null;
  const list = value.split(",").filter((s) => s.length > 0);
  const replace = (i: number, t: string) => onChange(list.map((x, j) => (j === i ? t : x)).join(","));
  const add = (t: string) => onChange(list.includes(t) ? value : [...list, t].join(","));
  return (
    <div className="text-[11px] mt-1 flex flex-col gap-1">
      {r.targets.map((t, i) => (
        <div key={i} className="border border-line rounded px-1 py-0.5">
          {t.single
            ? <span>&quot;{t.input}&quot; is token <b className="font-mono">{showTok(t.pieces[0])}</b> (id {t.ids[0]})
                {!t.has_leading_space && <span className="text-warn"> · no leading space: a word in the middle of a sentence usually starts with one</span>}</span>
            : <span className="text-bad">&quot;{t.input}&quot; is {t.ids.length} tokens [{t.pieces.map(showTok).join(" | ")}]; a target must be one token</span>}
          {t.variants.length > 0 && <div className="flex flex-wrap gap-1 mt-0.5 items-center"><span className="text-muted">did you mean</span>
            {t.variants.map((v) => <button key={v.id} className="font-mono border border-line rounded px-1 hover:bg-panel-2" title={`id ${v.id}`}
              onClick={() => replace(i, v.text)}>{showTok(v.text)}</button>)}</div>}
        </div>))}
      {r.prompt_predictions && <div>
        <span className="text-muted">model&apos;s next-token predictions after the prompt &quot;…{(prompt ?? "").slice(-40)}&quot; (click to add as a target):</span>
        <div className="flex flex-wrap gap-1 mt-0.5">{r.prompt_predictions.map((p) => (
          <button key={p.id} className="font-mono border border-line rounded px-1 hover:bg-panel-2" title={`id ${p.id}`} onClick={() => add(p.text)}>
            {showTok(p.text)} <span className="text-muted">{p.prob.toFixed(3)}</span></button>))}</div>
      </div>}
      <div className="text-muted">Targets are exact: case and the leading space matter (·Paris ≠ Paris ≠ par). · = space.</div>
    </div>
  );
}
