"use client";

import { useEffect, useMemo, useRef } from "react";
import type { ReplayEngine, FeatureSeries } from "@/lib/replayEngine";
import { colorForFeature, featureById } from "@/lib/features";

const ROW_H = 14;
const LABEL_W = 148;
const TOP_PAD = 18; // room for turn markers / annotations

/**
 * Per-token heat timeline: one column per token across the whole conversation,
 * one row per feature. The static heat map is rendered once to an offscreen
 * canvas; each engine tick only recomposites it with the playhead and the
 * played/unplayed dimming. Click or drag anywhere to scrub (engine.seek).
 */
export function HeatStrip({
  engine,
  series,
  featureIds,
}: {
  engine: ReplayEngine;
  series: FeatureSeries;
  featureIds: string[];
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);

  const height = TOP_PAD + featureIds.length * ROW_H + 6;

  const annotations = useMemo(() => {
    const out: { tokenIndex: number; text: string }[] = [];
    engine.replay.turns.forEach((turn, ti) => {
      if (turn.annotation) out.push({ tokenIndex: engine.turnStarts[ti], text: turn.annotation });
    });
    return out;
  }, [engine]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let base: HTMLCanvasElement | null = null;
    let baseW = 0;
    let disposed = false;

    // canvas ignores CSS variables in ctx.font, so resolve the family once
    const mono =
      getComputedStyle(document.documentElement).getPropertyValue("--font-plex-mono").trim() ||
      "monospace";
    const labelFont = `9.5px ${mono}, monospace`;

    const plotW = () => canvas.clientWidth - LABEL_W;
    const colX = (i: number) => LABEL_W + (i / Math.max(1, engine.length - 1)) * (plotW() - 1);

    /** Render labels + heat cells + turn boundaries once per size. */
    const renderBase = () => {
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth;
      base = document.createElement("canvas");
      base.width = Math.round(w * dpr);
      base.height = Math.round(height * dpr);
      baseW = w;
      const b = base.getContext("2d")!;
      b.setTransform(dpr, 0, 0, dpr, 0, 0);

      // row labels
      featureIds.forEach((id, r) => {
        const def = featureById(id);
        const yTop = TOP_PAD + r * ROW_H;
        b.fillStyle = "rgba(124,138,150,0.9)";
        b.font = labelFont;
        b.textBaseline = "middle";
        const name = def?.name ?? id;
        b.fillText(name.length > 22 ? name.slice(0, 21) + "…" : name, 8, yTop + ROW_H / 2);
        // row separator
        b.strokeStyle = "rgba(26,34,43,0.8)";
        b.beginPath();
        b.moveTo(LABEL_W, yTop + ROW_H - 0.5);
        b.lineTo(w, yTop + ROW_H - 0.5);
        b.stroke();
      });

      // heat cells
      const cw = Math.max(1, (plotW() - 1) / engine.length);
      featureIds.forEach((id, r) => {
        const data = series.byFeature.get(id);
        const def = featureById(id);
        if (!data || !def) return;
        const color = colorForFeature(id);
        const yTop = TOP_PAD + r * ROW_H + 1.5;
        for (let i = 0; i < engine.length; i++) {
          const v = data[i];
          if (v <= 0) continue;
          const frac = Math.min(1, v / def.displayMax);
          b.globalAlpha = 0.08 + frac * 0.92;
          b.fillStyle = color;
          b.fillRect(colX(i), yTop, Math.max(cw, 1.5), ROW_H - 3);
        }
      });
      b.globalAlpha = 1;

      // turn boundaries + role ticks
      engine.replay.turns.forEach((turn, ti) => {
        const x = colX(engine.turnStarts[ti]);
        b.strokeStyle = "rgba(38,49,64,0.9)";
        b.beginPath();
        b.moveTo(x, TOP_PAD - 4);
        b.lineTo(x, height - 4);
        b.stroke();
        b.fillStyle = turn.role === "user" ? "rgba(124,138,150,0.85)" : "rgba(61,214,140,0.75)";
        b.font = `8px ${mono}, monospace`;
        b.textBaseline = "alphabetic";
        b.fillText(turn.role === "user" ? "U" : "A", x + 3, 10);
      });

      // annotation markers
      b.fillStyle = "rgba(75,163,227,0.9)";
      for (const a of annotations) {
        const x = colX(a.tokenIndex);
        b.beginPath();
        b.moveTo(x, TOP_PAD - 2);
        b.lineTo(x - 3.5, TOP_PAD - 9);
        b.lineTo(x + 3.5, TOP_PAD - 9);
        b.closePath();
        b.fill();
      }
    };

    const composite = (tokenIndex: number) => {
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth;
      if (w <= 0) return; // not laid out yet; the ResizeObserver will call back
      // canvas sizes are whole numbers: compare rounded, or fractional scaling
      // (125%, 150%) looks like a resize on every tick
      const pw = Math.round(w * dpr);
      const ph = Math.round(height * dpr);
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw;
        canvas.height = ph;
        base = null;
      }
      if (!base || baseW !== w) renderBase();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, height);
      ctx.drawImage(base!, 0, 0, w, height);

      // dim the unplayed region
      const px = tokenIndex >= 0 ? colX(Math.min(tokenIndex, engine.length - 1)) : LABEL_W;
      ctx.fillStyle = "rgba(7,9,12,0.55)";
      ctx.fillRect(px, TOP_PAD - 4, w - px, height - TOP_PAD);

      // playhead with phosphor glow + sweep gradient trailing it
      const trail = ctx.createLinearGradient(px - 46, 0, px, 0);
      trail.addColorStop(0, "rgba(61,214,140,0)");
      trail.addColorStop(1, "rgba(61,214,140,0.10)");
      ctx.fillStyle = trail;
      ctx.fillRect(px - 46, TOP_PAD - 4, 46, height - TOP_PAD);

      ctx.shadowColor = "rgba(61,214,140,0.9)";
      ctx.shadowBlur = 6;
      ctx.strokeStyle = "rgba(61,214,140,0.95)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px + 0.5, TOP_PAD - 6);
      ctx.lineTo(px + 0.5, height - 3);
      ctx.stroke();
      ctx.shadowBlur = 0;

      // playhead cap
      ctx.beginPath();
      ctx.arc(px + 0.5, TOP_PAD - 6, 2, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(61,214,140,1)";
      ctx.fill();
    };

    composite(engine.current.tokenIndex);
    // the first draw may beat the webfont; redraw the labels once it is in
    document.fonts.load(labelFont).then(
      () => {
        if (disposed) return;
        base = null;
        composite(engine.current.tokenIndex);
      },
      () => {}, // keep the fallback font
    );
    const unsub = engine.subscribe((tick) => composite(tick.tokenIndex));
    const ro = new ResizeObserver(() => composite(engine.current.tokenIndex));
    ro.observe(canvas);
    return () => {
      disposed = true;
      unsub();
      ro.disconnect();
    };
  }, [engine, series, featureIds, height, annotations]);

  const seekFromEvent = (e: React.PointerEvent) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const frac = (x - LABEL_W) / Math.max(1, rect.width - LABEL_W);
    engine.seek(Math.round(frac * (engine.length - 1)));
  };

  return (
    <div ref={wrapRef} className="relative px-2 py-2">
      <canvas
        ref={canvasRef}
        style={{ height, width: "100%", cursor: "crosshair", touchAction: "none" }}
        onPointerDown={(e) => {
          dragging.current = true;
          (e.target as HTMLElement).setPointerCapture(e.pointerId);
          seekFromEvent(e);
        }}
        onPointerMove={(e) => dragging.current && seekFromEvent(e)}
        onPointerUp={() => {
          dragging.current = false;
        }}
        title="Click or drag to scrub"
      />
      {annotations.length > 0 && (
        <div className="mt-1 space-y-0.5 px-1">
          {annotations.map((a, i) => (
            <button
              key={i}
              onClick={() => engine.seek(a.tokenIndex)}
              className="block w-full truncate text-left text-[10.5px] text-ink-faint transition-colors hover:text-sig-blue"
              title={a.text}
            >
              <span className="marker-pulse text-sig-blue">▲</span> {a.text}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
