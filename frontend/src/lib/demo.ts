"use client";

import { useEffect, useState } from "react";
import { call } from "./api";

export type DemoBudget = {
  demo: true; models: string[]; max_job_minutes: number; isolation: string; resets: string; usd_per_hour_estimate: number;
  you_today_usd: number; you_limit_usd: number; your_network_today_usd: number; network_limit_usd: number;
  all_today_usd: number; all_today_limit_usd: number; all_month_usd: number; all_month_limit_usd: number;
};

/** Spending status when the backend is the public demo; null on a private deployment. Refreshes every 15 s. */
export function useDemo(backend: string): DemoBudget | null {
  const [d, setD] = useState<DemoBudget | null>(null);
  useEffect(() => {
    let alive = true;
    const get = () => call<DemoBudget>(backend, "/demo/budget").then((r) => alive && setD(r)).catch(() => alive && setD(null));
    get();
    const t = setInterval(get, 15000);
    return () => { alive = false; clearInterval(t); };
  }, [backend]);
  return d;
}
