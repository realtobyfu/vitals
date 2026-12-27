import { REPO_URL } from "@/lib/links";

export function Footer() {
  return (
    <footer className="border-t border-line">
      <div className="mx-auto flex max-w-[1600px] flex-col gap-2 px-4 py-4 sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <p className="text-[11.5px] leading-relaxed text-ink-dim">
          <span className="mr-1.5 inline-block h-1.5 w-1.5 rounded-full bg-sig-red align-middle" />
          Research instrument — not a mental-health tool. If you&apos;re in crisis: call or text{" "}
          <a href="tel:988" className="text-ink underline decoration-line-strong underline-offset-2">
            988
          </a>{" "}
          (US) or visit{" "}
          <a
            href="https://findahelpline.com"
            target="_blank"
            rel="noopener noreferrer"
            className="text-ink underline decoration-line-strong underline-offset-2"
          >
            findahelpline.com
          </a>
          .
        </p>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <a
            href={REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="whitespace-nowrap text-[11.5px] text-ink underline decoration-line-strong underline-offset-2"
          >
            Source code
          </a>
          <p className="num text-[10px] tracking-[0.12em] text-ink-faint">
            GEMMA-SCOPE-2-4B-IT-RES · LAYER 17 · 16K WIDTH
          </p>
        </div>
      </div>
    </footer>
  );
}
