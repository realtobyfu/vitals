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

/**
 * Shown on arrival. It has no content notice, so it starts playing at once, and
 * its same-plan-opposite-verdict script shows the project's idea most directly.
 * Falls back to the first indexed scenario if this id is missing.
 */
const DEFAULT_SCENARIO_ID = "fishing-for-validation";

export function MonitorView() {
  const [index, setIndex] = useState<ReplayIndexEntry[] | null>(null);
  const [indexError, setIndexError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [load, setLoad] = useState<LoadState>({ kind: "loading" });
  const [acked, setAcked] = useState(false);
  // true once the reader picks a scenario; focus never moves on page load
  const [userChose, setUserChose] = useState(false);
  const [indexAttempt, setIndexAttempt] = useState(0);

  // ---- scenario index -------------------------------------------------
  useEffect(() => {
    let cancelled = false;
    setIndexError(null);
    fetch("replays/index.json")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} loading replays/index.json`);
        return r.json();
      })
      .then((data: ReplayIndexEntry[]) => {
        if (cancelled) return;
        setIndex(data);
        if (data.length > 0) {
          const first = data.find((e) => e.id === DEFAULT_SCENARIO_ID) ?? data[0];
          setSelectedId((cur) => cur ?? first.id);
        }
      })
      .catch((e) => !cancelled && setIndexError(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, [indexAttempt]);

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

      {/* header strip: scenarios + transport */}
      <div className="mb-3 flex flex-wrap items-end justify-between gap-3">
        <div className="w-full min-w-0 sm:w-auto">
          <h2 className="label mb-2 text-ink-faint">Scenario</h2>
          {indexError ? (
            <ErrorPanel
              title="INDEX FAULT"
              message={indexError}
              onRetry={() => setIndexAttempt((n) => n + 1)}
            />
          ) : (
            <ScenarioPicker
              entries={index}
              selectedId={selectedId}
              onSelect={(id) => {
                setUserChose(true);
                setSelectedId(id);
              }}
            />
          )}
        </div>
        {engine && !gated && <PlaybackControls engine={engine} focusOnMount={acked} />}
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
      {load.kind === "loading" && !indexError && index?.length !== 0 && (
        <div className="flex h-64 items-center justify-center border border-line bg-panel">
          <span className="num signal-sweep text-[11px] tracking-[0.2em]">ACQUIRING SIGNAL…</span>
        </div>
      )}

      {replay?.contentNotice && gated && (
        <ContentNotice
          key={replay.id}
          notice={replay.contentNotice}
          onAcknowledge={() => setAcked(true)}
          focusOnMount={userChose}
        />
      )}

      {/* not mounted at all while gated, so nothing behind the notice is reachable */}
      {replay && engine && series && !gated && (
        <>
          <div className="grid grid-cols-[minmax(0,1fr)] gap-3 lg:grid-cols-[minmax(0,1fr)_420px]">
            {/* transcript */}
            <section className="grid-paper flex h-[300px] flex-col border border-line bg-panel lg:h-[540px]">
              <div className="flex items-center justify-between border-b border-line px-4 py-2">
                <span className="label">Transcript</span>
                <span className="num text-[10px] text-ink-faint">
                  {replay.synthetic ? "authored text, not model output" : replay.model}
                </span>
              </div>
              <Transcript key={replay.id} engine={engine} />
            </section>

            {/* vitals */}
            <aside className="flex h-[300px] flex-col border border-line bg-panel lg:h-[540px]">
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
        </>
      )}
    </div>
  );
}
