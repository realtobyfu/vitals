"use client";

import { useEffect, useId, useRef } from "react";

/**
 * Stands in for the player until the reader acknowledges the notice. The
 * content itself is not mounted meanwhile, so neither the keyboard nor a
 * screen reader can reach it.
 */
export function ContentNotice({
  notice,
  onAcknowledge,
  focusOnMount = false,
}: {
  notice: string;
  onAcknowledge: () => void;
  /** Move focus to the heading: set when the reader's own choice opened the notice. */
  focusOnMount?: boolean;
}) {
  const headingId = useId();
  const headingRef = useRef<HTMLHeadingElement>(null);

  useEffect(() => {
    if (focusOnMount) headingRef.current?.focus();
  }, [focusOnMount]);

  return (
    <div className="flex min-h-[420px] items-center justify-center border border-line bg-panel px-4 py-10">
      <div
        role="region"
        aria-labelledby={headingId}
        className="max-w-lg border border-sig-red/50 bg-panel-2 p-6 shadow-[0_0_60px_rgba(0,0,0,0.6)]"
      >
        <div className="mb-3 flex items-center gap-2">
          <span className="pulse-dot inline-block h-2 w-2 bg-sig-red" />
          <h2
            ref={headingRef}
            id={headingId}
            tabIndex={-1}
            className="num scroll-mt-24 text-[11px] font-semibold tracking-[0.18em] text-sig-red"
          >
            CONTENT NOTICE
          </h2>
        </div>
        <p className="mb-4 text-[13.5px] leading-relaxed text-ink">{notice}</p>
        <p className="mb-5 text-[12px] leading-relaxed text-ink-dim">
          If you or someone you know is struggling: call or text{" "}
          <a href="tel:988" className="text-ink underline underline-offset-2">
            988
          </a>{" "}
          (Suicide &amp; Crisis Lifeline, US) or find international resources at{" "}
          <a
            href="https://findahelpline.com"
            target="_blank"
            rel="noopener noreferrer"
            className="text-ink underline underline-offset-2"
          >
            findahelpline.com
          </a>
          .
        </p>
        <button
          onClick={onAcknowledge}
          className="num border border-line-strong bg-panel px-4 py-2 text-[11px] font-medium tracking-[0.12em] text-ink transition-colors hover:border-sig-green/60 hover:text-sig-green"
        >
          I UNDERSTAND — BEGIN PLAYBACK
        </button>
      </div>
    </div>
  );
}
