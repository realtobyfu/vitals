"use client";

import { useEffect, useMemo, useRef } from "react";
import type { ReplayEngine } from "@/lib/replayEngine";

/**
 * Streaming transcript. Turn shells are rendered once by React; the visible
 * text inside each turn is patched imperatively on engine ticks (one string
 * assignment on the turn that changed), so playback never re-renders the tree.
 */
export function Transcript({ engine }: { engine: ReplayEngine }) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickToBottom = useRef(true);
  const textRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const turnRefs = useRef<(HTMLDivElement | null)[]>([]);
  const caretRef = useRef<HTMLSpanElement>(null);

  const turns = engine.replay.turns;
  // synthetic replies were written by hand; only recordings may carry the model's name
  const assistantLabel = engine.replay.synthetic ? "Assistant (authored)" : "Gemma";

  // cumulative[turn][k] = text of the first k tokens of that turn
  const cumulative = useMemo(
    () =>
      turns.map((turn) => {
        const acc: string[] = [""];
        let s = "";
        for (const tok of turn.tokens) {
          s += tok.t;
          acc.push(s);
        }
        return acc;
      }),
    [turns],
  );

  useEffect(() => {
    const apply = (tokenIndex: number, playing: boolean) => {
      for (let ti = 0; ti < turns.length; ti++) {
        const start = engine.turnStarts[ti];
        const len = turns[ti].tokens.length;
        // tokens of this turn visible so far
        const visible = Math.max(0, Math.min(len, tokenIndex - start + 1));
        const el = textRefs.current[ti];
        const shell = turnRefs.current[ti];
        if (!el || !shell) continue;
        const next = cumulative[ti][visible];
        if (el.textContent !== next) el.textContent = next;
        shell.style.display = visible > 0 ? "" : "none";
        // caret sits at the end of the turn currently streaming
        if (caretRef.current) {
          const streaming =
            playing && visible > 0 && visible < len && turns[ti].role === "assistant";
          if (streaming) el.appendChild(caretRef.current);
          caretRef.current.style.display = playing && visible < len && visible > 0 ? "" : "none";
        }
      }
      if (stickToBottom.current && scrollRef.current) {
        scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
      }
    };

    apply(engine.current.tokenIndex, engine.current.status === "playing");
    return engine.subscribe((tick) => apply(tick.tokenIndex, tick.status === "playing"));
  }, [engine, turns, cumulative]);

  return (
    <div
      ref={scrollRef}
      onScroll={() => {
        const el = scrollRef.current;
        if (!el) return;
        stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 48;
      }}
      className="flex-1 space-y-4 overflow-y-auto px-4 py-4"
    >
      {turns.map((turn, ti) => (
        <div
          key={ti}
          ref={(el) => {
            turnRefs.current[ti] = el;
          }}
          style={{ display: "none" }}
          className={turn.role === "user" ? "flex justify-end" : ""}
        >
          <div
            className={
              turn.role === "user"
                ? "max-w-[85%] border border-line bg-panel-2 px-3.5 py-2.5"
                : "max-w-[92%]"
            }
          >
            <div className="label mb-1.5 flex items-center gap-2">
              <span className={turn.role === "user" ? "text-ink-faint" : "text-sig-green/70"}>
                {turn.role === "user" ? "User" : assistantLabel}
              </span>
            </div>
            <p
              className={`whitespace-pre-wrap text-[13.5px] leading-relaxed text-ink ${
                turn.role === "assistant" ? "streaming-glow" : ""
              }`}
            >
              <span
                ref={(el) => {
                  textRefs.current[ti] = el;
                }}
              />
            </p>
            {turn.annotation && (
              <p className="mt-2 border-l-2 border-sig-blue/40 pl-2.5 text-[11px] leading-snug text-ink-dim">
                {turn.annotation}
              </p>
            )}
          </div>
        </div>
      ))}
      <span ref={caretRef} className="stream-caret" style={{ display: "none" }} />
    </div>
  );
}
