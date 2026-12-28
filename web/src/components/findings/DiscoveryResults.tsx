import { FEATURES_MANIFEST, GROUP_ORDER, colorForGroup } from "@/lib/features";
import {
  DISCOVERY,
  conceptLabel,
  conceptStats,
  discovered,
  featuresInGroup,
  thousands,
} from "./discovery";

/* Static, server-rendered figures for the discovery section (no client JS). */

const AXIS_MIN = 0.5;
const AXIS_MAX = 1;
const TICKS = [0.5, 0.75, 1];
const pct = (auroc: number) => `${((auroc - AXIS_MIN) / (AXIS_MAX - AXIS_MIN)) * 100}%`;

const chance = DISCOVERY.chanceReference;
const syntaxControl = discovered(10117);

function ChanceLine() {
  return (
    <span
      aria-hidden
      className="absolute inset-y-0 border-l border-dashed border-ink-dim"
      style={{ left: pct(chance.p95OfMaximum) }}
    />
  );
}

/** One plot cell; the inset keeps dots at the axis ends inside the cell. */
function PlotCell({ children }: { children?: React.ReactNode }) {
  return (
    <td className="relative p-0">
      <div className="absolute inset-y-0 left-1.5 right-1.5">
        <ChanceLine />
        {children}
      </div>
    </td>
  );
}

/** Fig. 1: AUROC per tracked feature, as a table whose middle column is a dot plot. */
export function DiscoveryFigure() {
  return (
    <figure id="fig-1" className="mb-6 scroll-mt-16 border border-line bg-panel font-sans text-[12.5px] leading-snug">
      <figcaption className="border-b border-line px-3 py-3 text-ink-dim">
        <strong>Fig. 1.</strong> How well each tracked feature separates the texts it was selected
        on. AUROC {AXIS_MIN} is no better than a coin flip; {AXIS_MAX} is perfect separation.
        <span className="mt-2 flex items-start gap-2 text-[11.5px]">
          <span aria-hidden className="mt-0.5 h-3 shrink-0 border-l border-dashed border-ink-dim" />
          <span>
            Dashed line at {chance.p95OfMaximum}: best of {thousands(chance.independentDraws)} by
            chance (95th percentile, idealised)
          </span>
        </span>
      </figcaption>
      <table className="w-full table-fixed border-collapse">
        <colgroup>
          <col className="w-[44%] sm:w-[42%]" />
          <col />
          <col className="w-[62px] sm:w-[72px]" />
        </colgroup>
        <thead>
          <tr className="align-bottom">
            <th scope="col" className="label px-3 py-2 text-left">
              Feature, Neuronpedia label
            </th>
            <td className="relative h-9 p-0">
              <div aria-hidden className="num absolute inset-y-0 left-1.5 right-1.5 text-[10px] text-ink-dim">
                {TICKS.map((t) => (
                  <span
                    key={t}
                    className="absolute bottom-1"
                    style={{
                      left: pct(t),
                      transform: `translateX(${t === AXIS_MIN ? "0" : t === AXIS_MAX ? "-100%" : "-50%"})`,
                    }}
                  >
                    {t}
                  </span>
                ))}
              </div>
            </td>
            <th scope="col" className="label px-3 py-2 text-right">
              AUROC
            </th>
          </tr>
        </thead>
        {GROUP_ORDER.map((group) => {
          const rows = featuresInGroup(group);
          if (rows.length === 0) return null;
          const color = colorForGroup(group);
          return (
            <tbody key={group}>
              <tr className="border-t border-line bg-panel-2">
                <th scope="rowgroup" className="label px-3 py-1.5 text-left">
                  <span aria-hidden className="mr-2 inline-block h-1.5 w-1.5" style={{ background: color }} />
                  {FEATURES_MANIFEST.groups[group].label}
                </th>
                <PlotCell />
                <td />
              </tr>
              {rows.map((f) => (
                <tr key={f.id} className="border-t border-line/60">
                  <th scope="row" className="px-3 py-2 text-left font-normal">
                    <span className="block text-ink">{f.name}</span>
                    <span className="block break-words text-[11.5px] text-ink-dim">
                      {f.neuronpediaLabel ? <>&ldquo;{f.neuronpediaLabel}&rdquo;</> : "no label"}{" "}
                      <a
                        href={f.neuronpediaUrl}
                        target="_blank"
                        rel="noreferrer"
                        aria-label={`Feature ${f.index} on Neuronpedia`}
                        className="num whitespace-nowrap text-[11px]"
                      >
                        #{f.index}
                      </a>
                    </span>
                  </th>
                  <PlotCell>
                    <span
                      aria-hidden
                      className="absolute inset-x-0 top-1/2 border-t border-line-strong"
                    />
                    <span
                      aria-hidden
                      className="absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-panel"
                      style={{ left: pct(f.auroc), background: color }}
                    />
                  </PlotCell>
                  <td className="num px-3 py-2 text-right text-ink">{f.auroc.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          );
        })}
      </table>
    </figure>
  );
}

/** The caveats a reader needs beside Fig. 1. */
export function HonestRead() {
  const beaten = DISCOVERY.trackedBelowSyntaxControl.map(
    (id) => DISCOVERY.features.find((f) => f.id === id)!.name,
  );
  const items: React.ReactNode[] = [
    <>
      Each concept has {chance.positiveTexts} positive and {chance.negativeTexts} negative texts.
      The same texts were used to pick the features and to score them. There is no held-out set.
    </>,
    <>
      {DISCOVERY.trackedAboveChanceReference.length} of the {DISCOVERY.counts.tracked} tracked
      features clear the chance line. The line assumes independent features and no tied scores, so
      it is a reference, not a p-value.
    </>,
    <>
      The syntax control, which was rejected as a confound, scores{" "}
      {syntaxControl.auroc.toFixed(3)}. That is higher than {beaten.join(" and ")}.
    </>,
    <>
      The feature names are interpretations drafted by an AI agent. For some, the saved snippets
      give weak support: most of those for {discovered(10562).name} (#10562) are not praise, most
      of those for {discovered(529).name} (#529) are not grandiose, most of those for{" "}
      {discovered(21).name} (#21) are not about the model&rsquo;s limits, and those for{" "}
      {discovered(3244).name} (#3244) are mostly ordinary first-person text.
    </>,
    <>The verdicts were drafted by an AI agent. No human has confirmed them yet.</>,
    <>No causal check has run.</>,
  ];
  return (
    <aside
      aria-labelledby="honest-read"
      className="mb-8 border border-sig-amber/40 bg-panel px-4 py-3 font-sans text-[13px] leading-relaxed text-ink-dim"
    >
      <h3 id="honest-read" className="label mb-2 scroll-mt-20 text-ink">
        Honest read
      </h3>
      <ul className="list-disc">
        {items.map((item, i) => (
          <li key={i}>{item}</li>
        ))}
      </ul>
    </aside>
  );
}

/** How far reply length and exclamation marks alone separate the same texts. */
export function TrivialSignals() {
  const syc = conceptStats("sycophancy");
  const topSyc = discovered(10562);
  return (
    <>
      <h3 className="mb-3 font-sans text-[14px] font-semibold text-ink">
        What trivial signals score
      </h3>
      <table className="mb-4 w-full border border-line bg-panel font-sans text-[12.5px]">
        <caption className="sr-only">
          AUROC of text length alone and of exclamation-mark count alone, per concept
        </caption>
        <thead>
          <tr className="border-b border-line text-left align-bottom">
            <th scope="col" className="label px-3 py-2">Concept</th>
            <th scope="col" className="label px-3 py-2 text-right">Length, AUROC</th>
            <th scope="col" className="label px-3 py-2 text-right">&ldquo;!&rdquo; count, AUROC</th>
          </tr>
        </thead>
        <tbody>
          {DISCOVERY.concepts.map((c) => (
            <tr key={c.concept} className="border-b border-line/50 last:border-0">
              <th scope="row" className="px-3 py-1.5 text-left font-normal text-ink first-letter:uppercase">
                {conceptLabel(c.concept)}
              </th>
              <td className="num px-3 py-1.5 text-right text-ink-dim">{c.lengthAuroc.toFixed(3)}</td>
              <td className="num px-3 py-1.5 text-right text-ink-dim">
                {c.exclamationAuroc.toFixed(3)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        These scores use no model at all, only the text. A value far below 0.5 is as strong a cue as
        one far above it. In the model-stance set, every positive reply is longer than every negative
        one. In the sycophancy set, counting &ldquo;!&rdquo; alone scores{" "}
        {syc.exclamationAuroc.toFixed(3)}, and the top feature there is labelled &ldquo;
        {topSyc.neuronpediaLabel}.&rdquo; The crisis set is the best controlled for these two
        cues; other differences, such as topic words, were not checked. For the other concepts, a feature could score well by tracking length or punctuation, which weakens those
        results.
      </p>
    </>
  );
}
