"use client";

import { useEffect, useRef, useState } from "react";
import type { PlaybackStatus, Transport } from "@/lib/replayEngine";

const SPEEDS = [1, 2, 4];

function IconButton({
  onClick,
  title,
  children,
  active,
  ref,
}: {
  onClick: () => void;
  title: string;
  children: React.ReactNode;
  active?: boolean;
  ref?: React.Ref<HTMLButtonElement>;
}) {
  return (
    <button
      ref={ref}
      onClick={onClick}
      title={title}
      aria-label={title}
      className={`flex h-8 w-8 scroll-mt-16 items-center justify-center border text-[13px] transition-colors ${
        active
          ? "border-sig-green/60 bg-panel-2 text-sig-green"
          : "border-line bg-panel text-ink-dim hover:border-line-strong hover:text-ink"
      }`}
    >
      {children}
    </button>
  );
}

export function PlaybackControls({
  engine,
  focusOnMount = false,
}: {
  engine: Transport;
  /** Take focus when mounted: set after a content notice is acknowledged. */
  focusOnMount?: boolean;
}) {
  const [status, setStatus] = useState<PlaybackStatus>(engine.getStatus());
  const [speed, setSpeed] = useState(engine.getSpeed());
  const counterRef = useRef<HTMLSpanElement>(null);
  const playRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (focusOnMount) playRef.current?.focus();
  }, [focusOnMount]);

  useEffect(() => {
    setStatus(engine.getStatus());
    return engine.subscribe((tick) => {
      // status changes are rare -> state; token counter is hot -> ref
      setStatus(tick.status);
      if (counterRef.current) {
        const cur = String(Math.max(0, tick.tokenIndex + 1)).padStart(4, "0");
        counterRef.current.textContent = `${cur}/${String(engine.length).padStart(4, "0")}`;
      }
    });
  }, [engine]);

  const playing = status === "playing";

  return (
    <div className="flex items-center gap-2">
      <span className="num mr-1 hidden text-[10px] tracking-[0.14em] text-ink-faint sm:inline">
        TOK <span ref={counterRef}>0000/{String(engine.length).padStart(4, "0")}</span>
      </span>

      <IconButton onClick={() => engine.restart()} title="Restart">
        {/* restart */}
        <svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.3">
          <path d="M2 2v3h3" />
          <path d="M2.5 5A4 4 0 1 1 2 7.5" />
        </svg>
      </IconButton>

      <IconButton
        ref={playRef}
        onClick={() => engine.toggle()}
        title={playing ? "Pause" : "Play"}
        active={playing}
      >
        {playing ? (
          <svg width="10" height="10" viewBox="0 0 10 10" fill="currentColor">
            <rect x="1" y="0.5" width="3" height="9" />
            <rect x="6" y="0.5" width="3" height="9" />
          </svg>
        ) : (
          <svg width="10" height="10" viewBox="0 0 10 10" fill="currentColor">
            <path d="M1.5 0.5 L9.5 5 L1.5 9.5 Z" />
          </svg>
        )}
      </IconButton>

      <IconButton onClick={() => engine.skipToEnd()} title="Skip to end">
        <svg width="12" height="10" viewBox="0 0 12 10" fill="currentColor">
          <path d="M0.5 0.5 L7 5 L0.5 9.5 Z" />
          <rect x="9" y="0.5" width="1.6" height="9" />
        </svg>
      </IconButton>

      <button
        onClick={() => {
          const next = SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length];
          engine.setSpeed(next);
          setSpeed(next);
        }}
        title="Playback speed"
        className="num h-8 w-10 border border-line bg-panel text-[11px] font-medium text-ink-dim transition-colors hover:border-line-strong hover:text-ink"
      >
        {speed}×
      </button>
    </div>
  );
}
