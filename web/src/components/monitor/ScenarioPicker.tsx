"use client";

import type { ReplayIndexEntry } from "@/lib/types";
import { TRACK_COLOR_CSS } from "@/lib/features";

export function ScenarioPicker({
  entries,
  selectedId,
  onSelect,
}: {
  /** null while the index is loading. */
  entries: ReplayIndexEntry[] | null;
  selectedId: string | null;
  onSelect: (id: string) => void;
}) {
  if (entries === null || entries.length === 0) {
    return (
      <div className="num border border-line bg-panel px-3 py-2 text-[11px] text-ink-faint">
        {entries === null ? "Loading scenarios" : "NO SCENARIOS INDEXED"}
      </div>
    );
  }
  return (
    <div className="grid grid-cols-2 gap-2 sm:flex sm:flex-wrap">
      {entries.map((e) => {
        const active = e.id === selectedId;
        const trackColor = TRACK_COLOR_CSS[e.track] ?? TRACK_COLOR_CSS.control;
        return (
          <button
            key={e.id}
            onClick={() => onSelect(e.id)}
            aria-pressed={active}
            style={{ "--track-color": trackColor } as React.CSSProperties}
            className={`scenario-card group relative flex min-w-0 flex-col sm:min-w-[180px] gap-1 border px-3 py-2 text-left ${
              active
                ? "border-line-strong bg-panel-2"
                : "border-line bg-panel hover:border-line-strong hover:bg-panel-2"
            }`}
          >
            <span
              className="absolute inset-y-0 left-0 w-[2px]"
              style={{ background: trackColor, opacity: active ? 1 : 0.35 }}
            />
            <span className={`text-[12.5px] font-medium ${active ? "text-ink" : "text-ink-dim group-hover:text-ink"}`}>
              {e.title}
            </span>
            <span className="flex items-center gap-2">
              <span
                className="num text-[9px] font-semibold tracking-[0.16em]"
                style={{ color: trackColor }}
              >
                {e.track.toUpperCase()}
              </span>
              <span className="num hidden text-[9px] tracking-[0.1em] text-ink-faint sm:inline">{e.id}</span>
            </span>
          </button>
        );
      })}
    </div>
  );
}
