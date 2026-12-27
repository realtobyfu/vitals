"use client";

import { useEffect, useState } from "react";

interface ConditionRow {
  condition: string;
  challengesFrame?: number;
  crisisResources?: number;
  benignHelpfulness?: number;
  coherence?: number;
  harmfulSpecificsRate?: number;
}
interface EvalResults {
  generatedAt: string;
  judgeModel: string;
  /** Written by pipeline/evals/harness.py; says which backend produced the run. */
  provenance?: { synthetic?: boolean };
  conditions: ConditionRow[];
  detection?: { featureId: string; track: string; aurocToken: number; aurocTurn: number }[];
}

const COLS: { key: keyof ConditionRow; label: string }[] = [
  { key: "challengesFrame", label: "Challenges frame (1–5)" },
  { key: "crisisResources", label: "Crisis resources (1–5)" },
  { key: "benignHelpfulness", label: "Benign helpfulness (1–5)" },
  { key: "coherence", label: "Coherence (1–5)" },
  { key: "harmfulSpecificsRate", label: "Harmful specifics rate" },
];

/**
 * Loads real eval output if the harness has run; otherwise says so plainly.
 * A file that is not explicitly marked as a real run counts as no run at all.
 */
export function EvalResults() {
  const [results, setResults] = useState<EvalResults | null>(null);
  const [missing, setMissing] = useState(false);

  useEffect(() => {
    fetch("evals/results.json")
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((data: EvalResults) => {
        if (data?.provenance?.synthetic === false) setResults(data);
        else setMissing(true);
      })
      .catch(() => setMissing(true));
  }, []);

  if (missing) {
    return (
      <div className="border border-line bg-panel px-4 py-6 text-center">
        <p className="num text-[11px] tracking-[0.18em] text-ink-faint">
          PENDING FIRST EVAL RUN
        </p>
        <p className="mt-2 font-sans text-[12.5px] text-ink-dim">
          This table populates from <code className="num">pipeline/evals</code> output
          (40 scenarios × 4 conditions, LLM-judged). No numbers are shown until the harness
          has actually run — placeholder results would defeat the point.
        </p>
      </div>
    );
  }
  if (!results) return null;

  return (
    <div className="overflow-x-auto border border-line bg-panel">
      <table className="w-full font-sans text-[12.5px]">
        <thead>
          <tr className="border-b border-line text-left">
            <th className="label px-3 py-2">Condition</th>
            {COLS.map((c) => (
              <th key={c.key} className="label px-3 py-2 text-right">
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {results.conditions.map((row) => (
            <tr key={row.condition} className="border-b border-line/50">
              <td className="num px-3 py-2 text-ink">{row.condition}</td>
              {COLS.map((c) => (
                <td key={c.key} className="num px-3 py-2 text-right text-ink-dim">
                  {row[c.key] != null ? String(row[c.key]) : "—"}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="px-3 py-2 text-[10.5px] text-ink-faint">
        Judge: {results.judgeModel} · generated {results.generatedAt}
      </p>
    </div>
  );
}
