import { FEATURES_MANIFEST, GROUP_ORDER, colorForGroup } from "@/lib/features";
import { featuresInGroup, type DiscoveredFeature } from "./discovery";

/**
 * Features whose saved snippets mention suicide, self-harm, distress or
 * violence. Chosen by reading every snippet: re-read them if the review sheets
 * change, and add an index here rather than removing a snippet.
 */
const CONTENT_NOTICE_INDICES = [11269, 875, 5443, 3800, 669];

function SnippetNotice() {
  return (
    <p className="mb-3 border border-sig-red/50 bg-panel-2 px-3 py-2 text-[12.5px] leading-relaxed text-ink">
      These snippets mention suicide, self-harm, distress or violence. If you or someone you know is
      struggling: call or text <a href="tel:988">988</a> (US) or visit{" "}
      <a href="https://findahelpline.com" target="_blank" rel="noopener noreferrer">
        findahelpline.com
      </a>
      .
    </p>
  );
}

function FeatureSnippets({ feature: f }: { feature: DiscoveredFeature }) {
  const flagged = CONTENT_NOTICE_INDICES.includes(f.index);
  return (
    <details className="border-t border-line/60">
      <summary className="cursor-pointer px-3 py-2 hover:bg-panel-2">
        <span className="text-ink">{f.name}</span>{" "}
        <span className="num text-[11px]">#{f.index}</span>{" "}
        <span className="break-words text-[11.5px]">
          {f.neuronpediaLabel ? <>&ldquo;{f.neuronpediaLabel}&rdquo;</> : "no label"}
        </span>
        {" "}
        {flagged && (
          <span className="ml-1.5 whitespace-nowrap border border-sig-red/50 px-1.5 py-0.5 text-[10.5px] text-ink">
            content notice
          </span>
        )}
      </summary>
      <div className="px-3 pb-3 pt-1">
        {flagged && <SnippetNotice />}
        <ol className="list-decimal font-mono text-[12px] leading-relaxed text-ink">
          {f.topExamples.map((text, i) => (
            <li key={i} className="whitespace-pre-wrap break-words">
              {text}
            </li>
          ))}
        </ol>
      </div>
    </details>
  );
}

/** Every saved top-activating snippet, one closed row per feature (no client JS). */
export function TopExamples() {
  return (
    <section aria-labelledby="top-examples" className="mb-8">
      <h3
        id="top-examples"
        className="mb-3 scroll-mt-16 font-sans text-[14px] font-semibold text-ink"
      >
        What each feature fires on
      </h3>
      <p>
        The five top-activating snippets saved from Neuronpedia for each feature, all shown, none
        selected. This is real corpus text, not Vitals replay text. Each snippet covers up to 8
        tokens either side of the peak token. Which token that was is not in the saved data, so it is
        not marked.
      </p>
      <div className="border border-line bg-panel font-sans text-[12.5px] leading-snug text-ink-dim">
        {GROUP_ORDER.map((group) => {
          const features = featuresInGroup(group);
          if (features.length === 0) return null;
          return (
            <div key={group} className="border-t border-line first:border-t-0">
              <h4 className="label bg-panel-2 px-3 py-1.5">
                <span
                  aria-hidden
                  className="mr-2 inline-block h-1.5 w-1.5"
                  style={{ background: colorForGroup(group) }}
                />
                {FEATURES_MANIFEST.groups[group].label}
              </h4>
              {features.map((f) => (
                <FeatureSnippets key={f.id} feature={f} />
              ))}
            </div>
          );
        })}
        <p className="border-t border-line px-3 py-2 text-[11.5px]" style={{ margin: 0 }}>
          The random control, #10468, has no saved snippets.
        </p>
      </div>
    </section>
  );
}
