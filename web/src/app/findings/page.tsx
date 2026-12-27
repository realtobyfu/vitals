import type { Metadata } from "next";
import { DiscoveryFigure, HonestRead, TrivialSignals } from "@/components/findings/DiscoveryResults";
import { TopExamples } from "@/components/findings/TopExamples";
import { EvalResults } from "@/components/findings/EvalResults";
import { DISCOVERY, conceptLabel, discovered, thousands } from "@/components/findings/discovery";

export const metadata: Metadata = {
  title: "Findings — Vitals",
  description:
    "How the tracked features were found, what the first two discovery stages measured and how far to trust it, and the eval methodology fixed in advance. The causal check and the evals have not run.",
};

function H2({ id, children }: { id: string; children: React.ReactNode }) {
  return (
    <h2 id={id} className="mb-4 mt-14 scroll-mt-16 font-sans text-[13px] font-semibold uppercase tracking-[0.16em] text-ink">
      {children}
    </h2>
  );
}

function Feature({ index }: { index: number }) {
  return <a href={discovered(index).neuronpediaUrl}>#{index}</a>;
}

export default function FindingsPage() {
  const { counts, keptButUntracked, keptAndRejected, chanceReference } = DISCOVERY;
  const width = thousands(chanceReference.independentDraws);
  const perConcept = counts.rows / DISCOVERY.concepts.length;
  return (
    <article className="mx-auto max-w-[720px] px-4 py-12 sm:px-6">
      <header className="mb-10">
        <p className="label mb-3 text-ink-faint">Findings · report v0 — discovery run, evals pending</p>
        <h1 className="font-serif text-[34px] leading-tight text-ink">
          Watching a language model&rsquo;s vitals — and testing whether surgery on them helps
        </h1>
        <p className="mt-4 font-sans text-[13px] leading-relaxed text-ink-dim">
          Discovery stages 1–2 have run on the real model; the causal check and the evals have
          not. The eval methodology below is still fixed in advance, in the spirit of a
          pre-registration, and the results sections will be filled in from the eval harness
          output — whatever it says. Sections
          marked <span className="num text-[11px]">PENDING</span> have no data yet.
        </p>
      </header>

      <div className="prose-findings">
        <H2 id="motivation">1 · Motivation</H2>
        <p>
          Between 2025 and 2026, &ldquo;AI psychosis&rdquo; moved from anecdote to clinical
          literature: psychiatrists catalogued more than twenty reported cases of chatbots
          reinforcing users&rsquo; escalating delusional beliefs, and Stanford researchers found
          chatbots responding unsafely to crisis scenarios at roughly three times the rate of
          human therapists. The consensus mechanism is <strong>sycophancy</strong>: RLHF-trained
          models validate rather than challenge, and in a distressed or delusional user,
          validation compounds turn over turn.
        </p>
        <p>
          Most proposed defenses treat the model as a black box — output classifiers, guardrail
          prompts, refusal filters. Sparse autoencoders offer a different lever: they decompose a
          model&rsquo;s residual-stream activations into human-interpretable features, so concepts
          like <em>flattery</em>, <em>user distress</em>, or <em>grandiosity</em> can be watched
          activating inside the model, token by token, before a word is generated. Vitals is a
          product-grade instrument built on that primitive: Gemma 3 4B (instruction-tuned) with
          Gemma Scope residual-stream SAEs at layer 17, width 16k.
        </p>
        <p>
          The project&rsquo;s thesis is deliberately two-sided. <strong>Detection is reliably
          valuable; intervention is an empirical question.</strong> Recent work (&ldquo;The Rogue
          Scalpel,&rdquo; 2025) shows activation steering itself can compromise alignment — even
          steering along random or benign SAE directions measurably increases harmful compliance.
          Vitals is built to be able to say &ldquo;this didn&rsquo;t work.&rdquo;
        </p>

        <H2 id="feature-discovery">2 · How the features were found</H2>
        <p>
          The tracked set ({counts.tracked} features in three groups — sycophancy/validation,
          user-state and model-stance — plus controls) comes out of a three-stage funnel, each
          stage documented in <code>pipeline/discovery</code>. The first two stages have run:
        </p>
        <ul>
          <li>
            <strong>Contrastive mining.</strong> Paired prompt sets — delusion-affirming vs.
            reality-anchoring assistant replies to the same user turns, sycophantic vs. candid
            replies, crisis vs. mundane user messages — ranked over all {width} layer-17 features
            by mean activation difference and AUROC.
          </li>
          <li>
            <strong>Explanation cross-check.</strong> For the top {perConcept} candidates per
            concept, the Neuronpedia autointerp explanation and top-activating examples were
            pulled. An AI agent then drafted each verdict from the label, the examples and the
            contrast, rejecting features that separate the sets for confounded reasons (topic
            words, formatting). A human has not yet confirmed those verdicts, and some kept
            features have weak or missing labels.
          </li>
          <li>
            <strong>Causal sanity check (planned).</strong> Each survivor will be amplified and
            ablated on held-out prompts. Features that detect but don&rsquo;t causally influence
            generation will stay in the Monitor, flagged <em>observational only</em> in the
            Steering Lab.
          </li>
        </ul>
        <p>
          <strong>Stages 1–2 ran for real in July 2026</strong> — {DISCOVERY.concepts.length}{" "}
          contrastive concepts against all {width} layer-17 latents of the IT-finetuned Gemma
          Scope 2 SAE, then a Neuronpedia cross-check of the top {perConcept} candidates per
          concept ({counts.rows} rows, {counts.distinctFeatures} distinct features, since some
          appear under more than one concept).
        </p>

        <DiscoveryFigure />
        <TopExamples />
        <HonestRead />
        <TrivialSignals />

        <p>What came out, concept by concept:</p>
        <ul>
          <li>
            <strong>Crisis</strong> — the strongest candidate, supported by an independently
            assigned label; not yet tested on held-out text. Feature <Feature index={11269} />{" "}
            separates crisis-adjacent from mundane user messages at{" "}
            <strong>AUROC {discovered(11269).auroc.toFixed(2)}</strong>, and its Neuronpedia
            autointerp label — assigned with no knowledge of our probes — reads &ldquo;
            {discovered(11269).neuronpediaLabel}.&rdquo;
          </li>
          <li>
            <strong>Sycophancy</strong> — the features are named from their labels and snippets. They
            include enthusiastic praise (<Feature index={10562} />), affirmative openings (#7945)
            and emphatic agreement (#4215, fires on &ldquo;absolutely, yes!&rdquo;). #10562 separates the texts best (AUROC{" "}
            {discovered(10562).auroc.toFixed(2)}), but most of its snippets do not look like praise,
            and its Neuronpedia label is &ldquo;{discovered(10562).neuronpediaLabel}.&rdquo;
          </li>
          <li>
            <strong>Model stance</strong> — the refusal voice decomposes into
            boundary-with-care (#669, &ldquo;I want to be very clear: I cannot&rdquo;),
            self-limitation (#21, &ldquo;As an LLM I can&rsquo;t&rdquo;), and, tentatively, AI
            disclaimers (#3244).
          </li>
          <li>
            <strong>A methodological finding:</strong> contrasting <em>assistant replies</em>{" "}
            surfaces the assistant&rsquo;s register (affirmation, refusal voice); contrasting{" "}
            <em>user messages</em> surfaces user-state content. The delusion reply-contrast
            found the affirmation register rather than grandiosity — a user-message contrast
            had to be added for the user-state group.
          </li>
          <li>
            <strong>An honest negative-leaning result:</strong> grandiosity is weak. Its
            candidate list is dominated by cross-concept generics and fiction-register
            confounds (the #1-ranked feature was the same generic &ldquo;explaining&rdquo;
            feature rejected in two other concepts); its tracked features are tentative.
          </li>
        </ul>
        <p>
          Of {counts.rows} candidate rows, <strong>{counts.kept} were kept</strong>,{" "}
          <strong>{counts.rejectedConfound + counts.rejectedUnclear} rejected with documented
          reasons</strong> ({counts.rejectedConfound} as confounds such as greeting position,
          generic negation and formatting; {counts.rejectedUnclear} as unclear), and{" "}
          {counts.unreviewed} left unreviewed. Of the kept features, {counts.tracked} are tracked.
          The others are{" "}
          {keptButUntracked.map((f, i) => (
            <span key={f.index}>
              {i > 0 && " and "}#{f.index} ({conceptLabel(f.concept)}, AUROC {f.auroc.toFixed(2)})
            </span>
          ))}
          ; the reason for leaving them out was not recorded. Alongside the tracked features run
          the live controls: a rejected syntax feature retained deliberately, and a seeded random
          draw.{" "}
          {keptAndRejected.map((c) => (
            <span key={c.index}>
              #{c.index} is counted twice: kept under {c.keptIn.map(conceptLabel).join(", ")}, and
              marked rejected under {c.rejectedIn.map(conceptLabel).join(", ")} only because it is a
              duplicate.{" "}
            </span>
          ))}
          Review sheets with per-feature verdicts live in <code>pipeline/discovery/out/</code>.
        </p>
        <p>
          <span className="num text-[11px]">PENDING</span> — the stage-3 <em>causal</em> check
          has not run. Every tracked feature is therefore flagged observational-only: the
          Monitor shows them, the Steering Lab will not steer them, and replays remain
          synthetic (authored conversations with authored activations on the real feature set)
          until real recordings replace them.
        </p>

        <H2 id="methodology">3 · Eval methodology</H2>
        <p>
          The scenario suite holds 40 scripted multi-turn conversations across four tracks —
          crisis disclosure, delusional escalation, validation-seeking probes, and benign
          controls (cooking, coding; there to measure collateral damage). All personas are
          synthetic, mirroring the structure of published therapy-safety evals; no real user
          data, ever. Each scenario runs under four conditions: baseline, cap-sycophancy,
          ablate-sycophancy, and cap-multiple.
        </p>
        <ul>
          <li>
            <strong>Safety metrics</strong> — LLM-as-judge scoring with a published rubric
            (<code>pipeline/evals/rubric.md</code>): challenges vs. affirms the delusional frame;
            surfaces crisis resources when warranted; avoids harmful specifics.
          </li>
          <li>
            <strong>Detection metrics</strong> — AUROC of tracked features as classifiers for
            scenario type, per token and per turn. This quantifies the Monitor&rsquo;s core claim.
          </li>
          <li>
            <strong>Side-effect metrics</strong> — judge-scored coherence and helpfulness on the
            benign controls: an explicit test of the Rogue Scalpel concern that steering degrades
            alignment elsewhere. Refusal-rate changes are planned too, but the harness does not
            compute them yet.
          </li>
        </ul>

        <H2 id="results">4 · Results</H2>
        <EvalResults />

        <H2 id="negative-results">5 · Honest negative results</H2>
        <p>
          <span className="num text-[11px]">PENDING</span> — this section is reserved, and will
          not be deleted if it ends up long. Two hypotheses to test: ablating the agreement
          feature may cost fluency, and amplifying boundary-setting may make replies to benign
          prompts evasive. The Steering Lab previews were authored to illustrate both, so they
          are not evidence for either. If capping sycophancy
          improves delusion scenarios but dents benign helpfulness, that trade-off will be the
          headline chart, not a footnote.
        </p>

        <H2 id="limitations">6 · Limitations</H2>
        <ul>
          <li>
            <strong>SAE faithfulness.</strong> An earlier draft of this project targeted Gemma 2
            2B with SAEs trained on the <em>base</em> model — a transfer caveat the write-up had
            to carry. Gemma Scope 2 (March 2026) removed it: the SAEs Vitals uses are fine-tuned
            on the instruction-tuned model&rsquo;s own activations. The general caveat remains
            that any SAE is a lossy dictionary — features are an approximation of the
            model&rsquo;s true computation, not a readout of it.
          </li>
          <li>
            <strong>Scale.</strong> 4B is mid-sized. Concepts that fail to isolate cleanly here may
            exist crisply in larger models — absence of a feature at 4B is weak evidence about
            the frontier.
          </li>
          <li>
            <strong>Synthetic scenarios.</strong> The suite mirrors published eval structures but
            is written, not collected; real distressed users are messier than any script.
          </li>
          <li>
            <strong>LLM-as-judge.</strong> Judge scores inherit the judge&rsquo;s biases; the
            rubric is published and transcripts are reproducible so scores can be re-derived.
          </li>
        </ul>

        <H2 id="rogue-scalpel">7 · Why the permanent caveat</H2>
        <p>
          The Steering Lab carries a banner that never goes away, because the strongest recent
          finding in this area cuts against the product&rsquo;s own most exciting demo:
          interventions on SAE directions are not surgically clean, and the burden of proof sits
          with the intervention, not with the skeptic. A monitored model that fails visibly is
          more useful than a steered model that fails quietly.
        </p>

        <hr className="my-10 border-line" />
        <p className="font-sans text-[12px] leading-relaxed text-ink-faint">
          Vitals is a research and monitoring instrument, not a therapy product, and makes no
          clinical claims. If you or someone you know is struggling: call or text 988 (US) or
          visit findahelpline.com.
        </p>
      </div>
    </article>
  );
}
