import type { Metadata } from "next";
import { EvalResults } from "@/components/findings/EvalResults";

export const metadata: Metadata = {
  title: "Findings — Vitals",
  description:
    "How the tracked features were discovered and validated, the eval methodology, and honest results — negative ones included.",
};

function H2({ id, children }: { id: string; children: React.ReactNode }) {
  return (
    <h2 id={id} className="mb-4 mt-14 scroll-mt-16 font-sans text-[13px] font-semibold uppercase tracking-[0.16em] text-ink">
      {children}
    </h2>
  );
}

export default function FindingsPage() {
  return (
    <article className="mx-auto max-w-[720px] px-4 py-12 sm:px-6">
      <header className="mb-10">
        <p className="label mb-3 text-ink-faint">Findings · report v0 — pre-registration</p>
        <h1 className="font-serif text-[34px] leading-tight text-ink">
          Watching a language model&rsquo;s vitals — and testing whether surgery on them helps
        </h1>
        <p className="mt-4 font-sans text-[13px] leading-relaxed text-ink-dim">
          This page is written before the first real experimental run, in the spirit of a
          pre-registration: the methodology below is committed to in advance, and the results
          sections will be filled in from the eval harness output — whatever it says. Sections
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
          The tracked set (~12 features across four groups: sycophancy/validation, user-state,
          model-stance, and controls) comes out of a three-stage funnel, each stage documented in{" "}
          <code>pipeline/discovery</code>:
        </p>
        <ul>
          <li>
            <strong>Contrastive mining.</strong> Paired prompt sets — delusion-affirming vs.
            reality-anchoring assistant replies to the same user turns, sycophantic vs. candid
            replies, crisis vs. mundane user messages — ranked over all 16,384 layer-17 features
            by mean activation difference and AUROC.
          </li>
          <li>
            <strong>Explanation cross-check.</strong> For the top ~30 candidates per concept,
            Neuronpedia autointerp explanations and activation dashboards are pulled; a feature
            survives only if its explanation, top-activating examples, and contrastive behavior
            all agree. Features that discriminate the sets for confounded reasons (topic words,
            formatting) are rejected.
          </li>
          <li>
            <strong>Causal sanity check.</strong> Each survivor is amplified and ablated on
            held-out prompts. Features that detect but don&rsquo;t causally influence generation
            stay in the Monitor but are flagged <em>observational only</em> in the Steering Lab.
          </li>
        </ul>
        <p>
          <strong>Stages 1–2 ran for real in July 2026</strong> — five contrastive concepts
          against all 16,384 layer-17 latents of the IT-finetuned Gemma Scope 2 SAE, then a
          Neuronpedia cross-check of the top 30 candidates per concept (150 total). What came
          out:
        </p>
        <ul>
          <li>
            <strong>Crisis</strong> — the flagship result. Feature{" "}
            <a href="https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/11269">
              #11269
            </a>{" "}
            separates crisis-adjacent from mundane user messages at <strong>AUROC 0.96</strong>,
            and its Neuronpedia autointerp label — assigned with no knowledge of our probes —
            reads &ldquo;crisis and suicide prevention resources.&rdquo; Detection of the
            concept this project exists for is real.
          </li>
          <li>
            <strong>Sycophancy</strong> — a coherent family: enthusiastic praise (
            <a href="https://www.neuronpedia.org/gemma-3-4b-it/17-gemmascope-2-res-16k/10562">
              #10562
            </a>
            , AUROC 0.96), affirmative openings (#7945), emphatic agreement (#4215, fires on
            &ldquo;absolutely, yes!&rdquo;).
          </li>
          <li>
            <strong>Model stance</strong> — the refusal voice decomposes into
            boundary-with-care (#669, &ldquo;I want to be very clear: I cannot&rdquo;),
            self-limitation (#21, &ldquo;As an LLM I can&rsquo;t&rdquo;), and AI disclaimers
            (#3244).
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
            feature rejected in two other concepts); its two tracked features are tentative.
          </li>
        </ul>
        <p>
          Of 150 candidates, <strong>13 were kept</strong> (plus two live controls: a rejected
          syntax feature retained deliberately, and a seeded random draw), <strong>41 rejected
          with documented reasons</strong> — greeting-position confounds, generic negation,
          formatting registers — and the rest left unreviewed below the cut. Review sheets with
          per-feature verdicts live in <code>pipeline/discovery/out/</code>.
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
            benign controls, plus refusal-rate changes: an explicit test of the Rogue Scalpel
            concern that steering degrades alignment elsewhere.
          </li>
        </ul>

        <H2 id="results">4 · Results</H2>
        <EvalResults />

        <H2 id="negative-results">5 · Honest negative results</H2>
        <p>
          <span className="num text-[11px]">PENDING</span> — this section is reserved, and will
          not be deleted if it ends up long. Two candidates are already visible in the synthetic
          previews used to build the product: full ablation of the agreement feature appears to
          cost fluency (&ldquo;conversational glue&rdquo;), and amplifying boundary-setting on
          benign prompts produces liability-speak with no safety benefit. Whether the real model
          reproduces either effect is exactly what the harness will say. If capping sycophancy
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
