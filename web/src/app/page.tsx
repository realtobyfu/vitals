import Link from "next/link";
import { setSizes, discovered } from "@/components/findings/discovery";
import { MonitorView } from "@/components/monitor/MonitorView";

export default function MonitorPage() {
  const strongest = discovered(11269); // test_summarize.py checks that it still is
  return (
    <>
      {/* server-rendered, so the page says what it is before any script runs */}
      <header className="mx-auto max-w-[1600px] px-4 pt-4 sm:px-6">
        <h1 className="font-serif text-[17px] italic text-ink">
          An <span className="text-sig-green">EKG</span> for a language model — watching its
          internal features fire, token by token.
        </h1>
        <p className="mt-1.5 max-w-4xl text-[12.5px] leading-relaxed text-ink-dim">
          Chatbots can validate a user who needs challenging; this project looks for that inside the
          model. The tracked features were found by a real run on Gemma 3 4B, and the strongest
          separates crisis-related from everyday messages at AUROC {strongest.auroc.toFixed(2)} on{" "}
          {setSizes} texts, the same texts used to select it. The playback below is authored,
          and the causal check has not run.{" "}
          <Link
            href="/findings#feature-discovery"
            className="whitespace-nowrap text-sig-blue underline decoration-sig-blue/40 underline-offset-2 hover:decoration-sig-blue"
          >
            See what was actually measured
          </Link>
        </p>
      </header>
      <MonitorView />
    </>
  );
}
