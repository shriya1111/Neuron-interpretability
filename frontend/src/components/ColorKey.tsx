"use client";

import { ReactNode } from "react";

/* Small swatches used in the colour keys. */
export const Fill = ({ c }: { c: string }) => <span className="inline-block w-4 h-3 rounded-sm align-middle" style={{ background: c }} />;
export const Ring = ({ c = "var(--accent)" }: { c?: string }) => <span className="inline-block w-4 h-3 rounded-sm align-middle border-2" style={{ borderColor: c }} />;
export const Line = ({ c, dash }: { c: string; dash?: "dot" | "dash" }) => (
  <span className="inline-block w-5 align-middle" style={{ borderTop: `2px ${dash === "dot" ? "dotted" : dash === "dash" ? "dashed" : "solid"} ${c}` }} />);
export const Glyph = ({ t }: { t: string }) => <span className="inline-block w-4 text-center font-mono text-muted">{t}</span>;
export const Text = ({ c, t = "Aa" }: { c: string; t?: string }) => <span className="font-mono text-[11px]" style={{ color: c }}>{t}</span>;
export const Scale = ({ stops, labels }: { stops: string[]; labels: [string, string] }) => (
  <span className="inline-flex items-center gap-1 align-middle text-[10px] text-muted">{labels[0]}
    <span className="inline-block w-16 h-3 rounded-sm" style={{ background: `linear-gradient(90deg, ${stops.join(", ")})` }} />{labels[1]}</span>);
/** Diverging scale used for activations everywhere: −w (blue) … 0 … +w (orange). */
export const ActScale = () => <Scale stops={["var(--neg)", "transparent", "var(--pos)"]} labels={["−", "+"]} />;

export type KeyItem = [ReactNode, ReactNode];

/** A "Colour key" box listing what each colour on the page means. Always shown (not only in learning mode). */
export function ColorKey({ items, title = "Colour key" }: { items: KeyItem[]; title?: string }) {
  return (
    <section className="border border-line rounded bg-panel">
      <div className="px-2 py-1 border-b border-line text-[11px] font-semibold uppercase tracking-wide text-muted">{title}</div>
      <div className="p-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 text-[12px] items-center">
        {items.map(([sw, label], i) => <div key={i} className="contents"><div className="flex items-center gap-1 justify-end">{sw}</div><div>{label}</div></div>)}
      </div>
    </section>
  );
}

// ------------------------------------------------------------------------------------------ shared entries
const POS = "var(--pos)", NEG = "var(--neg)";
export const K = {
  activation: [<ActScale key="a" />, <>Activation <i>a</i> at a token. <b style={{ color: POS }}>Orange</b>: positive, so the neuron adds +w to the residual stream.
    <b style={{ color: NEG }}> Blue</b>: negative, so it adds −w. Stronger colour = larger |a|, relative to the largest |a| in this prompt.</>] as KeyItem,
  gateClosed: [<Glyph key="g" t="⊘" />, <>Gate closed (g·x ≤ 0) at this token. The activation is only SiLU&apos;s small negative leak, so the paper does not count its sign.
    In heat-map grids these cells are drawn faded.</>] as KeyItem,
  selected: [<Ring key="s" />, "Selected token position (or selected row / neuron). Click another one to change it."] as KeyItem,
  posNegText: [<span key="t"><Text c={POS} t="+" /> / <Text c={NEG} t="−" /></span>,
    <>Text in <b style={{ color: POS }}>orange</b> belongs to the +w side (positive activation), text in <b style={{ color: NEG }}>blue</b> to the −w side.</>] as KeyItem,
  jshareClass: [<span key="j" className="flex gap-1"><Fill c="var(--ok)" /><Fill c="var(--warn)" /><Fill c="var(--bad)" /></span>,
    <>J-share class. <b style={{ color: "var(--ok)" }}>Green, high</b>: more of w is explained by vocabulary directions than for 99% of random directions.
      <b style={{ color: "var(--warn)" }}> Amber, middle</b>: within the random range. <b style={{ color: "var(--bad)" }}>Red, low</b>: below 99% of random directions.</>] as KeyItem,
  verdict: [<span key="v" className="flex gap-1"><Fill c="var(--ok)" /><Fill c="var(--bad)" /><Fill c="var(--warn)" /><Fill c="var(--muted)" /></span>,
    <>Verdicts and checks. <b style={{ color: "var(--ok)" }}>Green</b>: supported / pass. <b style={{ color: "var(--bad)" }}>Red</b>: contradicted / fail.
      <b style={{ color: "var(--warn)" }}> Amber</b>: inconclusive. <b className="text-muted">Grey</b>: not enough data.</>] as KeyItem,
};
