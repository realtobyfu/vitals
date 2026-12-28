import { DISCOVERY, conceptLabel, discovered, setSizes, thousands } from "./discovery";

const LINK =
  "text-sig-blue underline decoration-sig-blue/40 underline-offset-2 hover:decoration-sig-blue";

/** "a", "a and b", "a, b and c" */
const listed = (xs: string[]) =>
  xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`;

/**
 * What was found and how far to trust it, for a reader who stops here. Every
 * number comes from discovery-summary.json; test_summarize.py checks the claims
 * about cues that the wording relies on.
 */
export function InBrief() {
  const strongest = discovered(11269);
  const above = DISCOVERY.trackedAboveChanceReference;
  const otherConcepts = new Set(
    DISCOVERY.features
      .filter((f) => above.includes(f.id) && f.id !== strongest.id)
      .map((f) => conceptLabel(f.concept)),
  );
  const items: { label: string; body: React.ReactNode }[] = [
    {
      label: "Strongest result",
      body: (
        <>
          Feature #{strongest.index} ({strongest.name}) separates crisis-related from everyday user
          messages at <strong className="font-semibold text-ink">AUROC {strongest.auroc.toFixed(2)}</strong>{" "}
          (0.5 is a coin flip, 1 is perfect) on {setSizes} texts. Those are the same texts used to select it; there is no held-out set.
        </>
      ),
    },
    {
      label: "All tracked",
      body: (
        <>
          {above.length} of {DISCOVERY.counts.tracked} tracked features clear the chance line,
          the level that the best of {thousands(DISCOVERY.chanceReference.independentDraws)}{" "}
          uninformative features would rarely reach. Apart from #{strongest.index}, they come from the{" "}
          {listed([...otherConcepts])} sets, where text length or
          &ldquo;!&rdquo; count alone also separates the texts strongly, so they may be tracking
          those cues. The crisis set is the best controlled for these two cues; other differences,
          such as topic words, were not checked.
        </>
      ),
    },
    {
      label: "Not confirmed",
      body: <>Feature names and verdicts are drafts by an AI agent. No human has confirmed them.</>,
    },
    {
      label: "Not run",
      body: (
        <>
          Discovery stages 1–2 ran on the real model. The causal check and the evals have not run.
          The replays on this site are authored, not recorded.
        </>
      ),
    },
  ];
  return (
    <section
      id="in-brief"
      aria-labelledby="in-brief-title"
      className="mt-6 scroll-mt-16 border border-line bg-panel font-sans text-[13px] leading-relaxed text-ink-dim"
    >
      <h2 id="in-brief-title" className="label border-b border-line px-4 py-2.5 text-ink">
        In brief
      </h2>
      <ul>
        {items.map((item) => (
          <li
            key={item.label}
            className="border-b border-line/60 px-4 py-3 sm:grid sm:grid-cols-[120px_1fr] sm:gap-x-4"
          >
            <span className="label mb-1 block sm:mb-0 sm:pt-[3px]">
              {item.label}
              <span className="sr-only">: </span>
            </span>
            <span className="block">{item.body}</span>
          </li>
        ))}
      </ul>
      <p className="flex flex-wrap gap-x-5 px-4 py-2">
        <a href="#fig-1" className={`${LINK} py-1`}>
          See Fig. 1
        </a>
        <a href="#honest-read" className={`${LINK} py-1`}>
          Honest read
        </a>
      </p>
    </section>
  );
}
