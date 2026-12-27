"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { REPO_URL } from "@/lib/links";
import { isLiveEnabled } from "@/lib/liveClient";

const LINKS = [
  { href: "/", label: "Monitor" },
  { href: "/lab", label: "Steering Lab" },
  { href: "/findings", label: "Findings" },
];

export function Nav() {
  const pathname = usePathname();
  const live = isLiveEnabled();

  return (
    <header className="sticky top-0 z-40 border-b border-line bg-bg/90 backdrop-blur-sm">
      <div className="mx-auto flex h-12 max-w-[1600px] items-center gap-2 px-4 sm:gap-6 sm:px-6">
        <Link href="/" className="flex items-baseline gap-2">
          {/* wordmark with pulse mark */}
          <svg width="18" height="14" viewBox="0 0 18 14" aria-hidden className="translate-y-[1px]">
            <polyline
              className="ekg-line"
              points="0,9 4,9 6,3 9,12 11,6 12,9 18,9"
              fill="none"
              stroke="var(--color-sig-green)"
              strokeWidth="1.5"
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          </svg>
          <span className="font-mono text-[15px] font-semibold tracking-tight text-ink max-[359px]:sr-only">vitals</span>
          <span className="label hidden text-ink-faint sm:inline">gemma-3-4b · L17 SAE</span>
        </Link>

        <nav className="ml-auto flex items-center sm:gap-1">
          {LINKS.map((l) => {
            const active = pathname === l.href;
            return (
              <Link
                key={l.href}
                href={l.href}
                aria-current={active ? "page" : undefined}
                className={`whitespace-nowrap px-2 py-1.5 text-[12px] font-medium tracking-wide transition-colors sm:px-3 ${
                  active
                    ? "border-b border-sig-green text-ink"
                    : "text-ink-dim hover:text-ink"
                }`}
              >
                {l.label}
              </Link>
            );
          })}
          {/* phones get this link in the footer; the nav has no room for it */}
          <a
            href={REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="hidden whitespace-nowrap px-3 py-1.5 text-[12px] font-medium tracking-wide text-ink-dim transition-colors hover:text-ink sm:inline"
          >
            Source
          </a>
        </nav>

        <div
          className="flex items-center gap-1.5 border border-line bg-panel px-2 py-1"
          title={
            live
              ? "Live mode: streaming real activations from the server."
              : "Replay mode: precomputed token streams and activations, played back in the browser."
          }
        >
          <span
            className={`pulse-dot inline-block h-1.5 w-1.5 rounded-full ${live ? "bg-sig-green" : "bg-sig-blue"}`}
          />
          <span className="sr-only">{live ? "Live mode" : "Replay mode"}</span>
          <span
            aria-hidden
            className="num hidden text-[10px] font-medium tracking-[0.14em] text-ink-dim sm:inline"
          >
            {live ? "LIVE" : "REPLAY"}
          </span>
        </div>
      </div>
    </header>
  );
}
