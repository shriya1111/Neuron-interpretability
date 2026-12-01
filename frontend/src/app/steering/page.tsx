"use client";

import { useState } from "react";
import { CrossLayerView, FacetsView, ShrinkView } from "@/components/SteeringViews";

const TABS = { cross: "Cross-layer injection (C.2)", shrink: "MLP shrink (C.1)", facets: "Concept facets (C.3)" } as const;

export default function Steering() {
  const [tab, setTab] = useState<keyof typeof TABS>("cross");
  return (
    <div className="h-full flex flex-col">
      <div className="flex gap-1 px-2 pt-1 border-b border-line shrink-0">
        {Object.entries(TABS).map(([k, v]) => <button key={k} onClick={() => setTab(k as keyof typeof TABS)}
          className={`px-2 py-1 text-[12px] rounded-t ${tab === k ? "bg-panel border border-b-0 border-line font-medium" : "text-muted"}`}>{v}</button>)}
      </div>
      <div className="flex-1 min-h-0">{tab === "cross" ? <CrossLayerView /> : tab === "shrink" ? <ShrinkView /> : <FacetsView />}</div>
    </div>
  );
}
