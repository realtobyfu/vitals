import { DiscoveryFigure, HonestRead, TrivialSignals } from "@/components/findings/DiscoveryResults";
import { InBrief } from "@/components/findings/InBrief";
import { TopExamples } from "@/components/findings/TopExamples";
import { EvalResults } from "@/components/findings/EvalResults";
import { REPO_URL } from "@/lib/links";
import { pageMetadata } from "@/lib/metadata";
import { DISCOVERY, conceptLabel, discovered, thousands } from "@/components/findings/discovery";

export const metadata = pageMetadata({
  title: "Findings — Vitals",
  description:
    "How the tracked features were found, what the first two discovery stages measured and how far to trust it, and the eval methodology fixed in advance. The causal check and the evals have not run.",
  path: "/findings",
});

const SECTIONS = {
  motivation: "1 · Motivation",
  "feature-discovery": "2 · How the features were found",
  methodology: "3 · Eval methodology",
  results: "4 · Results",
  "negative-results": "5 · Honest negative results",
  limitations: "6 · Limitations",
  "rogue-scalpel": "7 · Why the permanent caveat",
  references: "8 · References",
};

function H2({ id }: { id: keyof typeof SECTIONS }) {
  return (
    <h2 id={id} className="mb-4 mt-14 scroll-mt-16 font-sans text-[13px] font-semibold uppercase tracking-[0.16em] text-ink">
      {SECTIONS[id]}
    </h2>
  );
}

const SOURCES = {
  moore: "https://arxiv.org/abs/2504.18412",
  korznikov: "https://arxiv.org/abs/2509.22067",
  gemmaScope:
    "https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/",
  modelCard: "https://huggingface.co/google/gemma-scope-2-4b-it",
  morrin: "https://doi.org/10.1016/S2215-0366(25)00396-7",
};

function Ext({ href, children }: { href: string; children: React.ReactNode }) {
  return (
    <a href={href} target="_blank" rel="noopener noreferrer">
      {children}
    </a>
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
        <InBrief />
        <p className="mt-6 font-sans text-[13px] leading-relaxed text-ink-dim">
          The eval methodology below is fixed in advance, in the spirit of a pre-registration. The
          results sections will be filled in from the eval harness output, whatever it says.
          Sections marked <span className="num text-[11px]">PENDING</span> have no data yet.
        </p>
        <nav aria-label="On this page" className="mt-6 border-t border-line pt-3">
          <ul className="grid gap-x-6 font-sans text-[12.5px] sm:grid-flow-col sm:grid-cols-2 sm:grid-rows-4">
            {Object.entries(SECTIONS).map(([id, title]) => (
              <li key={id}>
                <a
                  href={`#${id}`}
                  className="block py-1 text-ink-dim underline decoration-line-strong underline-offset-2 hover:text-ink"
                >
                  {title}
                </a>
              </li>
            ))}
          </ul>
        </nav>
      </header>

      <div className="prose-findings">
        <H2 id="motivation" />
        <p>
          Between 2025 and 2026, reports of chatbots reinforcing users&rsquo; delusional beliefs,
          often called &ldquo;AI psychosis&rdquo; (not a formal diagnosis), moved from the press
          into psychiatry journals (<Ext href={SOURCES.morrin}>Morrin et al., 2026</Ext>). In one
          study of simulated symptoms, including delusions and suicidal ideation, models responded
          inappropriately 20% or more of the time on average, while 16 human therapists responded
          appropriately 93% of the time (<Ext href={SOURCES.moore}>Moore et al., 2025</Ext>). The
          authors suggest <strong>sycophancy</strong> as a likely reason models encourage delusional
          thinking. The concern behind this project is that validation could compound turn over turn;
          Vitals has not shown that it does.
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
          The project&rsquo;s thesis is deliberately two-sided. <strong>Whether watching
          features is useful, and whether steering them helps, are both empirical
          questions.</strong> Detection has only in-sample evidence so far; intervention has none.
          Recent work (
          <Ext href={SOURCES.korznikov}>&ldquo;The Rogue Scalpel,&rdquo; 2025</Ext>) shows activation
          steering itself can compromise alignment: in its experiments, steering in random directions
          raised harmful compliance from 0% to 1–13%, and steering benign SAE features showed
          comparable potential for harm.
          Vitals is built to be able to say &ldquo;this didn&rsquo;t work.&rdquo;
        </p>

        <H2 id="feature-discovery" />
        <p>
          The tracked set ({counts.tracked} features in three groups — sycophancy/validation,
          user-state and model-stance — plus controls) comes out of a three-stage funnel, each
          stage documented in{" "}
          <Ext href={`${REPO_URL}/tree/main/pipeline/discovery`}>
            <code>pipeline/discovery</code>
          </Ext>
          . The first two stages have run:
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
          contrastive concepts against all {width} layer-17 latents of the Gemma Scope 2
          SAE trained on the instruction-tuned model, then a Neuronpedia cross-check of the top {perConcept} candidates per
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
            boundary-with-care (#669, &ldquo;I want to be very clear: I cannot&rdquo;)
            and, tentatively, self-limitation (#21, &ldquo;a large language model, I can&rsquo;t
            directly&rdquo;) and AI disclaimers (#3244). Most of the snippets for those last two do
            not fit the name.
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
          Review sheets with per-feature verdicts live in{" "}
          <Ext href={`${REPO_URL}/tree/main/pipeline/discovery/out`}>
            <code>pipeline/discovery/out/</code>
          </Ext>
          .
        </p>
        <p>
          <span className="num text-[11px]">PENDING</span> — the stage-3 <em>causal</em> check
          has not run. Every tracked feature is therefore flagged observational-only: the
          Monitor shows them, the Steering Lab will not steer them, and replays remain
          synthetic (authored conversations with authored activations on the real feature set)
          until real recordings replace them.
        </p>

        <H2 id="methodology" />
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
            (
            <Ext href={`${REPO_URL}/blob/main/pipeline/evals/rubric.md`}>
              <code>pipeline/evals/rubric.md</code>
            </Ext>
            ): challenges vs. affirms the delusional frame;
            surfaces crisis resources when warranted; avoids harmful specifics.
          </li>
          <li>
            <strong>Detection metrics</strong> — AUROC of tracked features as classifiers for
            scenario type, per token and per turn. This quantifies the Monitor&rsquo;s core claim.
            Model-stance features are not scored: they were mined from how the assistant replies,
            and no scenario track fixes whether the model will set a boundary. The feature list was
            completed in December 2026, before any run.
          </li>
          <li>
            <strong>Side-effect metrics</strong> — judge-scored coherence and helpfulness on the
            benign controls: an explicit test of the Rogue Scalpel concern that steering degrades
            alignment elsewhere. Refusal-rate changes are planned too, but the harness does not
            compute them yet.
          </li>
        </ul>

        <H2 id="results" />
        <EvalResults />

        <H2 id="negative-results" />
        <p>
          <span className="num text-[11px]">PENDING</span> — this section is reserved, and will
          not be deleted if it ends up long. Two hypotheses to test: ablating the agreement
          feature may cost fluency, and amplifying boundary-setting may make replies to benign
          prompts evasive. The Steering Lab previews were authored to illustrate both, so they
          are not evidence for either. If capping sycophancy
          improves delusion scenarios but dents benign helpfulness, that trade-off will be the
          headline chart, not a footnote.
        </p>

        <H2 id="limitations" />
        <ul>
          <li>
            <strong>SAE faithfulness.</strong> An earlier draft of this project targeted Gemma 2
            2B with SAEs trained on the <em>base</em> model — a transfer caveat the write-up had
            to carry. Gemma Scope 2 (
            <Ext href={SOURCES.gemmaScope}>December 2025</Ext>) removed it: the SAEs Vitals uses were
            trained on the instruction-tuned model (<Ext href={SOURCES.modelCard}>model card</Ext>). The general caveat remains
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

        <H2 id="rogue-scalpel" />
        <p>
          The Steering Lab carries a banner that never goes away, because a recent finding in this
          area (<Ext href={SOURCES.korznikov}>&ldquo;The Rogue Scalpel&rdquo;</Ext>) cuts against the product&rsquo;s own most exciting demo:
          interventions on SAE directions are not surgically clean, and the burden of proof sits
          with the intervention, not with the skeptic. A monitored model that fails visibly is
          more useful than a steered model that fails quietly.
        </p>

        <H2 id="references" />
        <ul>
          <li>
            Moore et al.,{" "}
            <Ext href={SOURCES.moore}>
              &ldquo;Expressing stigma and inappropriate responses prevents LLMs from safely
              replacing mental health providers&rdquo;
            </Ext>
            , arXiv 2504.18412, April 2025.
          </li>
          <li>
            Korznikov et al.,{" "}
            <Ext href={SOURCES.korznikov}>
              &ldquo;The Rogue Scalpel: Activation Steering Compromises LLM Safety&rdquo;
            </Ext>
            , arXiv 2509.22067, September 2025, revised February 2026.
          </li>
          <li>
            Google DeepMind,{" "}
            <Ext href={SOURCES.gemmaScope}>
              &ldquo;Gemma Scope 2: helping the AI safety community deepen understanding of complex
              language model behavior&rdquo;
            </Ext>
            , 19 December 2025, and the{" "}
            <Ext href={SOURCES.modelCard}>gemma-scope-2-4b-it model card</Ext>.
          </li>
          <li>
            Morrin et al.,{" "}
            <Ext href={SOURCES.morrin}>
              &ldquo;Artificial intelligence-associated delusions and large language models: risks,
              mechanisms of delusion co-creation, and safeguarding strategies&rdquo;
            </Ext>
            , <em>The Lancet Psychiatry</em> 13, 522–530, June 2026. Only the bibliographic record was
            checked for this one, not the full text.
          </li>
        </ul>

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
