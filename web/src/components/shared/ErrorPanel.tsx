export function ErrorPanel({ title, message }: { title?: string; message: string }) {
  return (
    <div className="border border-sig-red/40 bg-panel p-6">
      <div className="mb-2 flex items-center gap-2">
        <span className="pulse-dot inline-block h-2 w-2 bg-sig-red" />
        <span className="num text-[11px] font-semibold tracking-[0.18em] text-sig-red">
          {title ?? "SIGNAL FAULT"}
        </span>
      </div>
      <p className="num max-w-2xl text-[12px] leading-relaxed text-ink-dim">{message}</p>
    </div>
  );
}
