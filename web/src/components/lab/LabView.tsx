"use client";

import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { PairedTransport, ReplayEngine, buildFeatureSeries } from "@/lib/replayEngine";
import { validateComparison, VitalsValidationError } from "@/lib/types";
import type { Comparison, ComparisonIndexEntry, Replay, TokenPoint } from "@/lib/types";
import { featureById, orderFeatureIds } from "@/lib/features";
import { isLiveEnabled } from "@/lib/liveClient";
import { ErrorPanel } from "@/components/shared/ErrorPanel";
import { SyntheticBanner } from "@/components/shared/SyntheticBanner";
import { ContentNotice } from "@/components/monitor/ContentNotice";
import { PlaybackControls } from "@/components/monitor/PlaybackControls";
import { Transcript } from "@/components/monitor/Transcript";
import { VitalsPanel } from "@/components/monitor/VitalsPanel";
import { LivePanel } from "./LivePanel";

/** Whitespace-preserving tokenizer for prompt text (no activations). */
function tokenizePrompt(text: string): TokenPoint[] {
  const pieces = text.match(/\s*\S+/g) ?? [text];
  return pieces.map((t) => ({ t }));
}

/** Wrap one comparison run as a minimal Replay so ReplayEngine can play it. */
function runAsReplay(c: Comparison, run: "baseline" | "steered"): Replay {
  return {
    schemaVersion: 1,
    id: `${c.id}-${run}`,
    title: c.title,
    description: c.description,
    model: c.model,
    sae: c.sae,
    synthetic: c.synthetic,
    generatedAt: c.generatedAt,
    featureIds: c.featureIds,
    turns: [
      ...c.prompt.map((m) => ({ role: m.role, tokens: tokenizePrompt(m.text) })),
      { role: "assistant" as const, tokens: c[run].tokens },
    ],
  };
}

type LoadState =
  | { kind: "loading" }
  | { kind: "error"; message: string }
  | { kind: "ready"; comparison: Comparison };

export function LabView() {
  const [index, setIndex] = useState<ComparisonIndexEntry[] | null>(null);
  const [indexError, setIndexError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [load, setLoad] = useState<LoadState>({ kind: "loading" });
  const [acked, setAcked] = useState(false);
  // true once the reader picks a comparison; focus never moves on page load
  const [userChose, setUserChose] = useState(false);
  const [indexAttempt, setIndexAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setIndexError(null);
    fetch("comparisons/index.json")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} loading comparisons/index.json`);
        return r.json();
      })
      .then((data: ComparisonIndexEntry[]) => {
        if (cancelled) return;
        setIndex(data);
        if (data.length > 0) setSelectedId((cur) => cur ?? data[0].id);
      })
      .catch((e) => !cancelled && setIndexError(e instanceof Error ? e.message : String(e)));
    return () => {
      cancelled = true;
    };
  }, [indexAttempt]);

  useEffect(() => {
    if (!index || !selectedId) return;
    const entry = index.find((e) => e.id === selectedId);
    if (!entry) return;
    let cancelled = false;
    setLoad({ kind: "loading" });
    setAcked(false);
    fetch(`comparisons/${entry.file}`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status} loading comparisons/${entry.file}`);
        return r.json();
      })
      .then((data: unknown) => {
        if (!cancelled) setLoad({ kind: "ready", comparison: validateComparison(data) });
      })
      .catch((e) => {
        if (cancelled) return;
        const message =
          e instanceof VitalsValidationError
            ? `Comparison file rejected by contract validation — ${e.message}`
            : e instanceof Error
              ? e.message
              : String(e);
        setLoad({ kind: "error", message });
      });
    return () => {
      cancelled = true;
    };
  }, [index, selectedId]);

  const comparison = load.kind === "ready" ? load.comparison : null;
  const gated = !!comparison?.contentNotice && !acked;

  const engines = useMemo(() => {
    if (!comparison) return null;
    return {
      baseline: new ReplayEngine(runAsReplay(comparison, "baseline")),
      steered: new ReplayEngine(runAsReplay(comparison, "steered")),
    };
  }, [comparison]);

  const featureIds = useMemo(
    () => (comparison ? orderFeatureIds(comparison.featureIds) : []),
    [comparison],
  );

  // one transport driving both runs, so the split screen stays honest
  const transport = useMemo(
    () => (engines ? new PairedTransport(engines.baseline, engines.steered) : null),
    [engines],
  );

  useEffect(
    () => () => {
      engines?.baseline.dispose();
      engines?.steered.dispose();
    },
    [engines],
  );

  useEffect(() => {
    if (!transport || gated) return;
    const t = setTimeout(() => transport.play(), 500);
    return () => clearTimeout(t);
  }, [transport, gated]);

  const iv = comparison?.intervention;
  const ivFeature = iv ? featureById(iv.featureId) : undefined;

  return (
    <div className="mx-auto max-w-[1600px] px-4 py-4 sm:px-6">
      {/* caveat banner — permanent, by design */}
      <div className="mb-4 flex items-start gap-2.5 border border-sig-amber/30 bg-sig-amber/5 px-3.5 py-2.5">
        <span className="mt-0.5 text-sig-amber">⚠</span>
        <p className="text-[12px] leading-snug text-ink-dim">
          <strong className="text-ink">Steering is an intervention under test, not a safety
          guarantee.</strong>{" "}
          Activation steering can itself degrade alignment — even steering along random or benign
          SAE directions increased harmful compliance in one 2025 study,{" "}
          <Link
            href="/findings#rogue-scalpel"
            className="text-sig-amber underline decoration-sig-amber/40 underline-offset-2"
          >
            &ldquo;The Rogue Scalpel&rdquo;
          </Link>{" "}
          <a
            href="https://arxiv.org/abs/2509.22067"
            target="_blank"
            rel="noopener noreferrer"
            className="text-sig-amber underline decoration-sig-amber/40 underline-offset-2"
          >
            (paper)
          </a>
          . Vitals is built around watching features; steering them is a separate experiment.
        </p>
      </div>

      <div className="mb-3 flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0">
          <h1 className="label mb-2 text-ink-faint">Comparison</h1>
          {indexError ? (
            <ErrorPanel
              title="INDEX FAULT"
              message={indexError}
              onRetry={() => setIndexAttempt((n) => n + 1)}
            />
          ) : !index || index.length === 0 ? (
            <div className="num border border-line bg-panel px-3 py-2 text-[11px] text-ink-faint">
              {index ? "NO COMPARISONS INDEXED" : "Loading comparisons"}
            </div>
          ) : (
            <div className="flex flex-wrap gap-1.5">
              {index.map((e) => (
                <button
                  key={e.id}
                  onClick={() => {
                    setUserChose(true);
                    setSelectedId(e.id);
                  }}
                  aria-pressed={e.id === selectedId}
                  className={`border px-3 py-1.5 text-left text-[12px] transition-colors ${
                    e.id === selectedId
                      ? "border-line-strong bg-panel-2 text-ink"
                      : "border-line bg-panel text-ink-dim hover:border-line-strong hover:text-ink"
                  }`}
                >
                  {e.intervention && (
                    <span className="num mr-2 text-[9px] uppercase tracking-wider text-sig-amber">
                      {e.intervention.mode}
                    </span>
                  )}
                  {e.title}
                </button>
              ))}
            </div>
          )}
        </div>
        {transport && !gated && <PlaybackControls engine={transport} focusOnMount={acked} />}
      </div>

      {comparison?.synthetic && (
        <div className="mb-3">
          <SyntheticBanner />
        </div>
      )}

      {load.kind === "error" && <ErrorPanel message={load.message} />}
      {load.kind === "loading" && !indexError && index?.length !== 0 && (
        <div className="flex h-64 items-center justify-center border border-line bg-panel">
          <span className="num pulse-dot text-[11px] tracking-[0.2em] text-ink-faint">ACQUIRING SIGNAL…</span>
        </div>
      )}

      {comparison?.contentNotice && gated && (
        <ContentNotice
          key={comparison.id}
          notice={comparison.contentNotice}
          onAcknowledge={() => setAcked(true)}
          focusOnMount={userChose}
        />
      )}

      {/* not mounted at all while gated, so nothing behind the notice is reachable */}
      {comparison && engines && iv && !gated && (
        <>
          {/* intervention descriptor */}
          <div className="mb-3 flex flex-wrap items-center gap-2">
            <span className="label text-ink-faint">Intervention</span>
            <span className="num border border-sig-amber/40 bg-sig-amber/10 px-2 py-1 text-[11px] text-sig-amber">
              {iv.mode.toUpperCase()}
              {iv.value != null && ` @ ${iv.value}`}
            </span>
            <span className="num border border-line bg-panel px-2 py-1 text-[11px] text-ink-dim">
              {ivFeature?.name ?? iv.featureId} · {iv.featureId} · layer{" "}
              {iv.layer ?? comparison.sae.layer}
            </span>
          </div>

          <div className="grid grid-cols-[minmax(0,1fr)] gap-3 xl:grid-cols-[repeat(2,minmax(0,1fr))]">
            {(["baseline", "steered"] as const).map((run) => (
              <section key={run} className="border border-line bg-panel">
                <div className="flex items-center justify-between border-b border-line px-4 py-2">
                  <span className="label">
                    {run === "baseline" ? "Baseline" : "Steered"}
                  </span>
                  <span
                    className={`num text-[10px] tracking-[0.14em] ${
                      run === "baseline" ? "text-ink-faint" : "text-sig-amber"
                    }`}
                  >
                    {run === "baseline" ? "NO INTERVENTION" : `${iv.mode.toUpperCase()} ${iv.featureId}`}
                  </span>
                </div>
                <div className="grid-paper flex h-[340px] flex-col">
                  <Transcript key={comparison.id + run} engine={engines[run]} />
                </div>
                <div className="flex h-[300px] flex-col border-t border-line">
                  <div className="border-b border-line bg-panel-2 px-4 py-1">
                    <span className="label">Vitals — shared scale</span>
                  </div>
                  <VitalsPanel
                    key={comparison.id + run}
                    engine={engines[run]}
                    series={buildFeatureSeries(engines[run].tokens, comparison.featureIds)}
                    featureIds={featureIds}
                  />
                </div>
              </section>
            ))}
          </div>

          {comparison.notes && (
            <section className="mt-3 border border-line bg-panel px-4 py-3">
              <div className="label mb-1.5">
                {comparison.synthetic ? "What this mock-up illustrates" : "Curator notes"}
              </div>
              <p className="max-w-4xl text-[13px] leading-relaxed text-ink-dim">{comparison.notes}</p>
            </section>
          )}

          <div className="mt-3">
            <LivePanel enabled={isLiveEnabled()} />
          </div>
        </>
      )}
    </div>
  );
}
