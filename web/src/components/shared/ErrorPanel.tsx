export function ErrorPanel({
  title,
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="border border-sig-red/40 bg-panel p-6">
      <div className="mb-2 flex items-center gap-2">
        <span className="pulse-dot inline-block h-2 w-2 bg-sig-red" />
        <span className="num text-[11px] font-semibold tracking-[0.18em] text-sig-red">
          {title ?? "SIGNAL FAULT"}
        </span>
      </div>
      <p className="num max-w-2xl text-[12px] leading-relaxed text-ink-dim">{message}</p>
      {onRetry && (
        <button
          onClick={onRetry}
          className="mt-4 border border-line-strong bg-panel-2 px-3 py-1.5 text-[12px] text-ink transition-colors hover:border-sig-green/60 hover:text-sig-green"
        >
          Retry
        </button>
      )}
    </div>
  );
}
