"use client";

import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { ReplayEngine, FeatureSeries } from "@/lib/replayEngine";
import type { FeatureDef, GroupId } from "@/lib/types";
import { FEATURES_MANIFEST, GROUP_ORDER, colorForGroup, featureById } from "@/lib/features";

const WINDOW = 110; // sparkline rolling window, in tokens

/**
 * The vitals panel: one row per tracked feature — rolling sparkline, numeric
 * readout, level bar — grouped like an anesthesia monitor. All per-token
 * drawing is imperative canvas work driven by engine ticks.
 */
export function VitalsPanel({
  engine,
  series,
  featureIds,
}: {
  engine: ReplayEngine;
  series: FeatureSeries;
  featureIds: string[];
}) {
  // Details open on hover (mouse) or by the row's button (touch, keyboard).
  // Hover wins while it lasts, so only one popover is ever visible.
  const [hoverId, setHoverId] = useState<string | null>(null);
  const [openId, setOpenId] = useState<string | null>(null);
  const activeId = hoverId ?? openId;
  const rootRef = useRef<HTMLDivElement>(null);

  const toggle = (id: string) => {
    setHoverId(null);
    setOpenId(openId === id && activeId === id ? null : id);
  };

  useEffect(() => {
    if (!activeId) return;
    const activeRow = () => rootRef.current?.querySelector(`[data-feature-row="${activeId}"]`);
    const close = () => {
      setHoverId(null);
      setOpenId(null);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      // the popover's link is about to unmount; keep focus on the row
      const row = activeRow();
      if (row?.contains(document.activeElement)) row.querySelector("button")?.focus();
      close();
    };
    const onOutside = (e: Event) => {
      if (!activeRow()?.contains(e.target as Node)) close();
    };
    document.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onOutside);
    document.addEventListener("focusin", onOutside);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onOutside);
      document.removeEventListener("focusin", onOutside);
    };
  }, [activeId]);

  const groups = useMemo(() => {
    const byGroup = new Map<GroupId, FeatureDef[]>();
    for (const id of featureIds) {
      const def = featureById(id);
      if (!def) continue;
      const list = byGroup.get(def.group) ?? [];
      list.push(def);
      byGroup.set(def.group, list);
    }
    return GROUP_ORDER.filter((g) => byGroup.has(g)).map((g) => ({
      group: g,
      label: FEATURES_MANIFEST.groups[g].label,
      features: byGroup.get(g)!,
    }));
  }, [featureIds]);

  return (
    <div ref={rootRef} className="relative flex-1 overflow-y-auto">
      {groups.map(({ group, label, features }) => (
        <section key={group}>
          <div className="sticky top-0 z-10 flex items-center gap-2 border-b border-line bg-panel-2 px-4 py-1">
            <span className="inline-block h-1.5 w-1.5" style={{ background: colorForGroup(group) }} />
            <span className="label">{label}</span>
          </div>
          {features.map((def) => (
            <FeatureRow
              key={def.id}
              def={def}
              engine={engine}
              series={series}
              expanded={activeId === def.id}
              pinned={hoverId === null && openId === def.id}
              onToggle={() => toggle(def.id)}
              onHover={(h) => setHoverId(h ? def.id : null)}
            />
          ))}
        </section>
      ))}
    </div>
  );
}

function FeatureRow({
  def,
  engine,
  series,
  expanded,
  pinned,
  onToggle,
  onHover,
}: {
  def: FeatureDef;
  engine: ReplayEngine;
  series: FeatureSeries;
  expanded: boolean;
  /** Opened by the button rather than by hover. */
  pinned: boolean;
  onToggle: () => void;
  onHover: (h: boolean) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const valueRef = useRef<HTMLSpanElement>(null);
  const barRef = useRef<HTMLDivElement>(null);
  const rowRef = useRef<HTMLDivElement>(null);
  const wasHot = useRef(false);
  const color = colorForGroup(def.group);
  const data = series.byFeature.get(def.id);
  const popoverRef = useRef<HTMLDivElement>(null);
  const popoverId = useId();

  // The panel scrolls, so it would cut off a popover below the last visible
  // rows: open upward when there is more room above than below.
  useLayoutEffect(() => {
    const pop = popoverRef.current;
    const row = rowRef.current;
    const panel = row?.parentElement?.parentElement;
    if (!expanded || !pop || !row || !panel) return;
    const rowBox = row.getBoundingClientRect();
    const panelBox = panel.getBoundingClientRect();
    const below = panelBox.bottom - rowBox.bottom;
    const above = rowBox.top - panelBox.top;
    // Opened by button, a popover taller than everything above the row could not
    // be scrolled into view; opening downward extends the scroll area instead.
    const reachable = !pinned || pop.offsetHeight <= above + panel.scrollTop;
    const up = pop.offsetHeight > below && above > below && reachable;
    pop.style.top = up ? "auto" : "100%";
    pop.style.bottom = up ? "100%" : "auto";
    // In a short panel neither side may have room. Opened by button, scroll the
    // popover into view. On hover that would move the row from under the pointer,
    // so slide the popover over its own row instead, unless that hides the button.
    if (!pinned) {
      const overlap = pop.offsetHeight - (up ? above : below);
      const button = row.querySelector("button")!.getBoundingClientRect();
      if (overlap > 0 && pop.getBoundingClientRect().left >= button.right) {
        pop.style[up ? "bottom" : "top"] = `calc(100% - ${overlap}px)`;
      }
      return;
    }
    const popBox = pop.getBoundingClientRect();
    if (popBox.top < panelBox.top) panel.scrollTop -= panelBox.top - popBox.top;
    else if (popBox.bottom > panelBox.bottom) panel.scrollTop += popBox.bottom - panelBox.bottom;
  }, [expanded, pinned]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !data) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const draw = (tokenIndex: number) => {
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      const pw = Math.round(w * dpr);
      const ph = Math.round(h * dpr);
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw;
        canvas.height = ph;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      // baseline
      ctx.strokeStyle = "rgba(201,212,222,0.10)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, h - 1.5);
      ctx.lineTo(w, h - 1.5);
      ctx.stroke();

      if (tokenIndex < 0) return;
      const end = Math.min(tokenIndex, data.length - 1);
      const start = Math.max(0, end - WINDOW + 1);
      const n = end - start + 1;
      const dx = w / (WINDOW - 1);
      const x0 = w - (n - 1) * dx; // right-aligned: newest sample at the right edge

      const y = (v: number) => {
        const frac = Math.min(1, v / def.displayMax);
        return h - 1.5 - frac * (h - 5);
      };

      // area fill
      ctx.beginPath();
      ctx.moveTo(x0, h - 1.5);
      for (let i = 0; i < n; i++) ctx.lineTo(x0 + i * dx, y(data[start + i]));
      ctx.lineTo(x0 + (n - 1) * dx, h - 1.5);
      ctx.closePath();
      ctx.fillStyle = color + "1f"; // ~12% alpha
      ctx.fill();

      // trace with phosphor glow — intensity follows the current level
      const cur = Math.min(1, data[end] / def.displayMax);
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = x0 + i * dx;
        const py = y(data[start + i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.shadowColor = color;
      ctx.shadowBlur = 2 + cur * 9;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      // tip dot, hot when the feature is hot
      ctx.beginPath();
      ctx.arc(x0 + (n - 1) * dx, y(data[end]), 1.8 + cur * 1.4, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.shadowBlur = 4 + cur * 12;
      ctx.fill();
      ctx.shadowBlur = 0;
    };

    const update = (tokenIndex: number) => {
      draw(tokenIndex);
      const v = tokenIndex >= 0 ? data[Math.min(tokenIndex, data.length - 1)] : 0;
      const frac = Math.min(1, v / def.displayMax);
      if (valueRef.current) {
        valueRef.current.textContent = v.toFixed(1);
        valueRef.current.style.textShadow =
          frac > 0.4 ? `0 0 ${4 + frac * 10}px ${color}` : "none";
      }
      if (barRef.current) {
        barRef.current.style.width = `${frac * 100}%`;
        barRef.current.style.boxShadow = frac > 0.4 ? `0 0 6px ${color}` : "none";
      }
      // alarm flash when a non-control feature crosses its alert level
      const hot = frac >= 0.6 && def.group !== "control";
      if (hot && !wasHot.current && rowRef.current) {
        rowRef.current.style.setProperty("--alarm-color", color);
        rowRef.current.classList.remove("row-alarm");
        void rowRef.current.offsetWidth; // restart the animation
        rowRef.current.classList.add("row-alarm");
      }
      wasHot.current = hot;
    };

    update(engine.current.tokenIndex);
    const unsub = engine.subscribe((tick) => update(tick.tokenIndex));
    const ro = new ResizeObserver(() => draw(engine.current.tokenIndex));
    ro.observe(canvas);
    return () => {
      unsub();
      ro.disconnect();
    };
  }, [engine, data, def.displayMax, def.group, color]);

  return (
    <div
      ref={rowRef}
      data-feature-row={def.id}
      className="relative border-b border-line/60 px-4 py-1.5 transition-colors hover:bg-panel-2"
      onMouseEnter={() => onHover(true)}
      onMouseLeave={() => onHover(false)}
    >
      {/* controls are dimmed here, not on the section, so their popover stays solid */}
      <div className={`flex items-center gap-3 ${def.group === "control" ? "opacity-60" : ""}`}>
        <button
          type="button"
          onClick={onToggle}
          aria-expanded={expanded}
          aria-controls={expanded ? popoverId : undefined}
          className="w-[132px] shrink-0 text-left"
        >
          <span className="block truncate text-[11.5px] font-medium leading-tight text-ink">
            {def.name}
          </span>
          <span className="num block text-[9px] tracking-wider text-ink-faint">{def.id}</span>
        </button>
        <canvas ref={canvasRef} className="h-[30px] min-w-0 flex-1" />
        <div className="w-[52px] shrink-0 text-right">
          <span ref={valueRef} className="num text-[13px] font-medium" style={{ color }}>
            0.0
          </span>
          <div className="relative mt-1 h-[3px] w-full overflow-hidden bg-panel-3">
            <div ref={barRef} className="h-full" style={{ background: color, width: "0%" }} />
            {/* one calibration sweep on scenario load */}
            <div
              className="calib-sweep absolute inset-y-0 left-0"
              style={{ background: color, opacity: 0 }}
            />
          </div>
        </div>
      </div>

      {expanded && (
        <div
          ref={popoverRef}
          id={popoverId}
          className="absolute right-2 z-30 w-72 border border-line-strong bg-panel-3 p-3 shadow-[0_8px_30px_rgba(0,0,0,0.6)]"
        >
          <div className="mb-1 flex items-center justify-between gap-2">
            <span className="text-[12px] font-semibold text-ink">{def.name}</span>
            {def.observationalOnly && (
              <span className="label border border-line px-1.5 py-0.5 text-[8px] text-ink-faint">
                observational only
              </span>
            )}
          </div>
          <p className="mb-2 text-[11.5px] leading-snug text-ink-dim">{def.description}</p>
          {def.discovery?.auroc != null && (
            <p className="num mb-2 text-[10px] tracking-wide text-ink-faint">
              mined AUROC {def.discovery.auroc.toFixed(2)} ({def.discovery.concept} contrast)
              {!def.discovery.causalChecked && " · causal check pending"}
            </p>
          )}
          <div className="flex items-center justify-between">
            <span className="num text-[10px] text-ink-faint">
              SAE #{def.saeIndex} · max {def.displayMax}
            </span>
            <a
              href={def.neuronpediaUrl}
              target="_blank"
              rel="noreferrer"
              className="text-[11px] text-sig-blue underline decoration-sig-blue/40 underline-offset-2 hover:decoration-sig-blue"
            >
              Neuronpedia →
            </a>
          </div>
        </div>
      )}
    </div>
  );
}
