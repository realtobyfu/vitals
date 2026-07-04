export function SyntheticBanner() {
  return (
    <div className="flex items-center gap-2 border border-line bg-panel px-3 py-1.5">
      <span className="inline-block h-1.5 w-1.5 rotate-45 bg-sig-amber" />
      <p className="num text-[10.5px] tracking-[0.08em] text-ink-dim">
        PLACEHOLDER DATA — activations are synthetic until the discovery pipeline runs.
      </p>
    </div>
  );
}
