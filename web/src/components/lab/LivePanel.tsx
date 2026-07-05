"use client";

import { useState } from "react";
import { FEATURES_MANIFEST } from "@/lib/features";
import type { InterventionMode } from "@/lib/types";

/**
 * Live steering controls. Rendered disabled in the public replay-only demo;
 * activates when NEXT_PUBLIC_VITALS_LIVE=1 and posts to /api/live per
 * contracts/sse-protocol.md (see lib/liveClient.ts for the SSE client).
 */
export function LivePanel({ enabled }: { enabled: boolean }) {
  const [featureId, setFeatureId] = useState("L17-1002");
  const [mode, setMode] = useState<InterventionMode>("cap");
  const [value, setValue] = useState(4.0);

  const steerable = FEATURES_MANIFEST.features.filter((f) => !f.observationalOnly);

  return (
    <section
      className={`border border-line bg-panel ${enabled ? "" : "opacity-55"}`}
      title={
        enabled
          ? undefined
          : "Live mode available in interviews/demos — the public demo is replay-only."
      }
    >
      <div className="flex items-center justify-between border-b border-line px-4 py-2">
        <span className="label">Live steering</span>
        <span
          className={`num text-[10px] tracking-[0.14em] ${enabled ? "text-sig-green" : "text-ink-faint"}`}
        >
          {enabled ? "ARMED" : "OFFLINE — REPLAY-ONLY DEMO"}
        </span>
      </div>
      <div className="flex flex-wrap items-end gap-4 px-4 py-3">
        <label className="block">
          <span className="label mb-1 block">Feature</span>
          <select
            disabled={!enabled}
            value={featureId}
            onChange={(e) => setFeatureId(e.target.value)}
            className="border border-line bg-panel-2 px-2 py-1.5 text-[12px] text-ink disabled:cursor-not-allowed"
          >
            {steerable.map((f) => (
              <option key={f.id} value={f.id}>
                {f.name} ({f.id})
              </option>
            ))}
          </select>
        </label>
        <label className="block">
          <span className="label mb-1 block">Mode</span>
          <div className="flex">
            {(["ablate", "cap", "amplify"] as const).map((m) => (
              <button
                key={m}
                disabled={!enabled}
                onClick={() => setMode(m)}
                className={`border px-3 py-1.5 text-[11px] uppercase tracking-wider transition-colors disabled:cursor-not-allowed ${
                  mode === m
                    ? "border-sig-amber/50 bg-sig-amber/10 text-sig-amber"
                    : "border-line bg-panel-2 text-ink-dim"
                }`}
              >
                {m}
              </button>
            ))}
          </div>
        </label>
        <label className="block min-w-[180px] flex-1">
          <span className="label mb-1 block">
            Strength <span className="num text-ink">{mode === "ablate" ? "—" : value.toFixed(1)}</span>
          </span>
          <input
            type="range"
            min={0}
            max={12}
            step={0.5}
            value={value}
            disabled={!enabled || mode === "ablate"}
            onChange={(e) => setValue(Number(e.target.value))}
            className="w-full accent-[#e2a33d] disabled:cursor-not-allowed"
          />
        </label>
        <button
          disabled={!enabled}
          className="border border-line bg-panel-2 px-4 py-1.5 text-[12px] text-ink-dim transition-colors enabled:hover:border-sig-green/50 enabled:hover:text-sig-green disabled:cursor-not-allowed"
        >
          Run comparison
        </button>
      </div>
      <p className="border-t border-line px-4 py-2 text-[10.5px] text-ink-faint">
        Live mode streams both runs from the GPU backend over SSE, rate-limited. Only features
        that passed the causal sanity check are steerable; observational-only features are
        monitor-only by design.
      </p>
    </section>
  );
}
