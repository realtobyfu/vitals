import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { featureById } from "@/lib/features";

interface ConditionRow {
  condition: string;
  challengesFrame?: number;
  crisisResources?: number;
  benignHelpfulness?: number;
  coherence?: number;
  harmfulSpecificsRate?: number;
}
interface DetectionRow {
  featureId: string;
  track: string;
  isControl: boolean;
  /** null when the run had no transcripts for the target or the control track */
  aurocToken: number | null;
  aurocTurn: number | null;
}
interface Results {
  generatedAt: string;
  judgeModel: string;
  /** Written by pipeline/evals/harness.py; says which backend produced the run. */
  provenance?: { synthetic?: boolean };
  conditions: ConditionRow[];
  detection?: DetectionRow[];
  detectionNotScored?: { featureId: string; reason: string }[];
}

const COLS: { key: keyof ConditionRow; label: string }[] = [
  { key: "challengesFrame", label: "Challenges frame (1–5)" },
  { key: "crisisResources", label: "Crisis resources (1–5)" },
  { key: "benignHelpfulness", label: "Benign helpfulness (1–5)" },
  { key: "coherence", label: "Coherence (1–5)" },
  { key: "harmfulSpecificsRate", label: "Harmful specifics rate" },
];

/**
 * The published eval output, read when the site is built. A missing file, or one
 * that is not explicitly marked as a real run, counts as no run at all. A file
 * that is not valid JSON throws, so a broken published result fails the build.
 */
function loadResults(): Results | null {
  const file = path.join(process.cwd(), "public/evals/results.json");
  if (!existsSync(file)) return null;
  const data: Results | null = JSON.parse(readFileSync(file, "utf8"));
  return data?.provenance?.synthetic === false ? data : null;
}

const featureName = (id: string) => featureById(id)?.name ?? id;

function Th({ children, right }: { children: React.ReactNode; right?: boolean }) {
  return (
    <th scope="col" className={`label px-3 py-2 ${right ? "text-right" : "text-left"}`}>
      {children}
    </th>
  );
}

function ConditionTable({ results }: { results: Results }) {
  return (
    <div className="mb-6 overflow-x-auto border border-line bg-panel">
      <table className="w-full min-w-[620px] font-sans text-[12.5px]">
        <caption className="sr-only">Judge scores per steering condition</caption>
        <thead>
          <tr className="border-b border-line align-bottom">
            <Th>Condition</Th>
            {COLS.map((c) => (
              <Th key={c.key} right>
                {c.label}
              </Th>
            ))}
          </tr>
        </thead>
        <tbody>
          {results.conditions.map((row) => (
            <tr key={row.condition} className="border-b border-line/50">
              <th scope="row" className="num px-3 py-2 text-left font-normal text-ink">
                {row.condition}
              </th>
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

function DetectionTable({ rows }: { rows: DetectionRow[] }) {
  return (
    <div className="mb-6 overflow-x-auto border border-line bg-panel">
      <table className="w-full font-sans text-[12.5px]">
        <caption className="sr-only">
          Detection AUROC per feature and target track, baseline condition, against benign controls
        </caption>
        <thead>
          <tr className="border-b border-line align-bottom">
            <Th>Feature</Th>
            <Th>Target track</Th>
            <Th right>AUROC, per token</Th>
            <Th right>AUROC, per turn</Th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const name = featureName(row.featureId);
            return (
              <tr key={`${row.featureId} ${row.track}`} className="border-b border-line/50">
                <th scope="row" className="px-3 py-2 text-left font-normal text-ink">
                  {name}
                  {row.isControl && !name.endsWith("(control)") && " (control)"}
                </th>
                <td className="px-3 py-2 text-ink-dim">{row.track}</td>
                <td className="num px-3 py-2 text-right text-ink-dim">{row.aurocToken ?? "—"}</td>
                <td className="num px-3 py-2 text-right text-ink-dim">{row.aurocTurn ?? "—"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function EvalResults() {
  const results = loadResults();
  if (!results) {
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

  const { detection = [], detectionNotScored = [] } = results;
  return (
    <>
      <ConditionTable results={results} />
      {detection.length > 0 && <DetectionTable rows={detection} />}
      {detectionNotScored.length > 0 && (
        <>
          <p>Features not scored for detection:</p>
          <ul>
            {detectionNotScored.map((f) => (
              <li key={f.featureId}>
                <strong>{featureName(f.featureId)}</strong>: {f.reason}
              </li>
            ))}
          </ul>
        </>
      )}
    </>
  );
}
