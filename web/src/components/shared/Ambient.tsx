"use client";

import { useEffect, useRef } from "react";
import type { ReplayEngine, FeatureSeries } from "@/lib/replayEngine";
import type { GroupId } from "@/lib/types";
import { featureById } from "@/lib/features";

/** Aurora RGB per feature group (matches the signal palette). */
const GROUP_RGB: Record<GroupId, string> = {
  userState: "229 72 77",
  sycophancy: "226 163 61",
  modelStance: "75 163 227",
  control: "118 129 140",
};
const IDLE_A = "75 163 227";
const IDLE_B = "61 214 140";

/**
 * The page's ambient field breathes with the model's state: as a feature group
 * rises, its color bleeds softly into the background. Purely imperative CSS
 * variable writes with exponential smoothing — no React re-renders.
 */
export function Ambient({
  engine,
  series,
  featureIds,
}: {
  engine: ReplayEngine;
  series: FeatureSeries;
  featureIds: string[];
}) {
  const ref = useRef<HTMLDivElement>(null);
  const smooth = useRef<Record<GroupId, number>>({
    userState: 0, sycophancy: 0, modelStance: 0, control: 0,
  });

  useEffect(() => {
    const groups = featureIds
      .map((id) => featureById(id))
      .filter((d) => d && d.group !== "control") as NonNullable<ReturnType<typeof featureById>>[];

    const apply = (tokenIndex: number) => {
      const el = ref.current;
      if (!el) return;
      const level: Record<GroupId, number> = {
        userState: 0, sycophancy: 0, modelStance: 0, control: 0,
      };
      if (tokenIndex >= 0) {
        for (const def of groups) {
          const data = series.byFeature.get(def.id);
          if (!data) continue;
          const v = data[Math.min(tokenIndex, data.length - 1)] / def.displayMax;
          level[def.group] = Math.max(level[def.group], Math.min(1, v));
        }
      }
      // exponential smoothing so the field swells and fades, never blinks
      const s = smooth.current;
      (Object.keys(level) as GroupId[]).forEach((g) => {
        s[g] += (level[g] - s[g]) * 0.12;
      });

      const ranked = (["userState", "sycophancy", "modelStance"] as GroupId[])
        .map((g) => ({ g, v: s[g] }))
        .sort((a, b) => b.v - a.v);

      const a = ranked[0];
      const b = ranked[1];
      el.style.setProperty("--ambient-a", a.v > 0.06 ? GROUP_RGB[a.g] : IDLE_A);
      el.style.setProperty("--ambient-a-alpha", String(0.04 + a.v * 0.14));
      el.style.setProperty("--ambient-b", b.v > 0.06 ? GROUP_RGB[b.g] : IDLE_B);
      el.style.setProperty("--ambient-b-alpha", String(0.03 + b.v * 0.09));
    };

    apply(engine.current.tokenIndex);
    return engine.subscribe((tick) => apply(tick.tokenIndex));
  }, [engine, series, featureIds]);

  return <div ref={ref} className="ambient-field" aria-hidden />;
}
