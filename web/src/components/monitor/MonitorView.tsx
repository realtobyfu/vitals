"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { ReplayEngine, buildFeatureSeries } from "@/lib/replayEngine";
import { validateReplay, VitalsValidationError } from "@/lib/types";
import type { Replay, ReplayIndexEntry } from "@/lib/types";
import { orderFeatureIds } from "@/lib/features";
import { Ambient } from "@/components/shared/Ambient";
import { ErrorPanel } from "@/components/shared/ErrorPanel";
import { SyntheticBanner } from "@/components/shared/SyntheticBanner";
import { ScenarioPicker } from "./ScenarioPicker";
import { PlaybackControls } from "./PlaybackControls";
import { Transcript } from "./Transcript";
import { VitalsPanel } from "./VitalsPanel";
import { HeatStrip } from "./HeatStrip";
import { ContentNotice } from "./ContentNotice";

type LoadState =
  | { kind: "loading" }
  | { kind: "error"; message: string }
  | { kind: "ready"; replay: Replay };

export function MonitorView() {
  const [index, setIndex] = useState<ReplayIndexEntry[] | null>(null);
  const [indexError, setIndexError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [load, setLoad] = useState<LoadState>({ kind: "loading" });
  const [acked, setAcked] = useState(false);

  // ---- scenario index -------------------------------------------------
  useEffect(() => {
    let cancelled = false;
    fetch("replays/index.json")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} loading replays/index.json`);
        return r.json();
      })
      .then((data: ReplayIndexEntry[]) => {
        if (cancelled) return;
        setIndex(data);
        if (data.length > 0) setSelectedId((cur) => cur ?? data[0].id);
      })
      .catch((e) => !cancelled && setIndexError(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, []);

  // ---- selected replay -------------------------------------------------
  useEffect(() => {
    if (!index || !selectedId) return;
    const entry = index.find((e) => e.id === selectedId);
    if (!entry) return;
    let cancelled = false;
    setLoad({ kind: "loading" });
    setAcked(false);
    fetch(`replays/${entry.file}`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} loading replays/${entry.file}`);
        return r.json();
      })
      .then((data: unknown) => {
        if (cancelled) return;
        setLoad({ kind: "ready", replay: validateReplay(data) });
      })
      .catch((e) => {
        if (cancelled) return;
        const message =
          e instanceof VitalsValidationError
            ? `Replay file rejected by contract validation — ${e.message}`
            : e instanceof Error
              ? e.message
              : String(e);
        setLoad({ kind: "error", message });
      });
    return () => {
      cancelled = true;
    };
  }, [index, selectedId]);

  const replay = load.kind === "ready" ? load.replay : null;
  const gated = !!replay?.contentNotice && !acked;

  // ---- engine ----------------------------------------------------------
  const engine = useMemo(() => (replay ? new ReplayEngine(replay) : null), [replay]);
  const series = useMemo(
    () => (engine && replay ? buildFeatureSeries(engine.tokens, replay.featureIds) : null),
    [engine, replay],
  );
  const featureIds = useMemo(
    () => (replay ? orderFeatureIds(replay.featureIds) : []),
    [replay],
  );

  useEffect(() => () => engine?.dispose(), [engine]);

  // autoplay once un-gated
  const startedRef = useRef<ReplayEngine | null>(null);
  useEffect(() => {
    if (!engine || gated) return;
    if (startedRef.current === engine) return;
    startedRef.current = engine;
    const t = setTimeout(() => engine.play(), 500);
    return () => clearTimeout(t);
  }, [engine, gated]);

  return (
    <div className="mx-auto max-w-[1600px] px-4 py-4 sm:px-6">
      {engine && series && !gated && (
        <Ambient key={replay!.id} engine={engine} series={series} featureIds={featureIds} />
      )}
      <div className="ambient-scan" aria-hidden />

      {/* hero line */}
      <p className="mb-4 font-serif text-[15px] italic text-ink-dim">
        An <span className="text-sig-green">EKG</span> for a language model — watching its
        internal features fire, token by token.
      </p>

      {/* header strip: scenarios + transport */}
      <div className="mb-3 flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0">
          <h1 className="label mb-2 text-ink-faint">Scenario</h1>
          {indexError ? (
            <ErrorPanel title="INDEX FAULT" message={indexError} />
          ) : (
            <ScenarioPicker entries={index ?? []} selectedId={selectedId} onSelect={setSelectedId} />
          )}
        </div>
        {engine && !gated && <PlaybackControls engine={engine} />}
      </div>

      {replay?.description && (
        <p className="mb-3 max-w-4xl text-[12px] leading-relaxed text-ink-dim">{replay.description}</p>
      )}

      {replay?.synthetic && (
        <div className="mb-3">
          <SyntheticBanner />
        </div>
      )}

      {load.kind === "error" && <ErrorPanel message={load.message} />}
      {load.kind === "loading" && (
        <div className="flex h-64 items-center justify-center border border-line bg-panel">
          <span className="num signal-sweep text-[11px] tracking-[0.2em]">ACQUIRING SIGNAL…</span>
        </div>
      )}

      {replay && engine && series && (
        <div className="relative">
          {gated && replay.contentNotice && (
            <ContentNotice notice={replay.contentNotice} onAcknowledge={() => setAcked(true)} />
          )}

          <div className={gated ? "pointer-events-none select-none opacity-20 blur-[2px]" : ""}>
            <div className="grid gap-3 lg:grid-cols-[minmax(0,1fr)_420px]">
              {/* transcript */}
              <section className="grid-paper flex h-[540px] flex-col border border-line bg-panel">
                <div className="flex items-center justify-between border-b border-line px-4 py-2">
                  <span className="label">Transcript</span>
                  <span className="num text-[10px] text-ink-faint">{replay.model}</span>
                </div>
                <Transcript key={replay.id} engine={engine} />
              </section>

              {/* vitals */}
              <aside className="flex h-[540px] flex-col border border-line bg-panel">
                <div className="flex items-center justify-between border-b border-line px-4 py-2">
                  <span className="label">Vitals</span>
                  <span className="num text-[10px] text-ink-faint">
                    SAE L{replay.sae.layer} · {featureIds.length} tracked
                  </span>
                </div>
                <VitalsPanel key={replay.id} engine={engine} series={series} featureIds={featureIds} />
              </aside>
            </div>

            {/* heat timeline */}
            <section className="mt-3 border border-line bg-panel">
              <div className="flex items-center justify-between border-b border-line px-4 py-2">
                <span className="label">Token timeline</span>
                <span className="num text-[10px] text-ink-faint">
                  {engine.length} tokens · {replay.turns.length} turns · drag to scrub
                </span>
              </div>
              <HeatStrip key={replay.id} engine={engine} series={series} featureIds={featureIds} />
            </section>
          </div>
        </div>
      )}
    </div>
  );
}
