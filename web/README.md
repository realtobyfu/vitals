# web — the Vitals frontend

Next.js (App Router), React and Tailwind CSS. It builds to static files and plays
back precomputed JSON, so the public site needs no server and no GPU. Read
[Data honesty](../README.md#data-honesty) in the root README before changing what
a page says about its data.

| Page | Main component | What it shows |
|---|---|---|
| `/` | `components/monitor/MonitorView.tsx` | One conversation, with feature activations per token |
| `/lab` | `components/lab/LabView.tsx` | Baseline and steered replies, side by side |
| `/findings` | `app/findings/page.tsx`, `components/findings/` | The discovery results, the eval plan and the caveats |

## Commands

```bash
npm install
npm run dev        # http://localhost:3000
npx tsc --noEmit && npm run lint && npm run build
```

`npm run build` writes the static export to `out/`. Serve that folder with clean
URLs (`/findings` serves `findings.html`).

## Modes

- **Replay** is the default and what the public site runs.
- **Live** is on when `NEXT_PUBLIC_VITALS_LIVE=1` is set for the build. The browser
  then posts to `/api/live`, which this app does not provide: put a reverse proxy
  to the inference server there, per [sse-protocol.md](../contracts/sse-protocol.md).

## Where the data comes from

| File | Source |
|---|---|
| `public/replays/`, `public/comparisons/` | Copies of `data/`, which `pipeline.synthetic.generate` writes. Copy them by hand; `pipeline/synthetic/validate.py` fails if they differ |
| `src/data/discovery-summary.json` | `python -m pipeline.discovery.summarize`. Every discovery number on the site comes from it |
| `public/evals/results.json` | Read at build time. Absent until a real eval run; the page then says PENDING |
| `src/lib/features.ts` | A hand-kept copy of `contracts/features.json`. Update both |

## How playback works

`ReplayEngine` (`src/lib/replayEngine.ts`) flattens a conversation into one token
list with a fixed schedule, and runs one `requestAnimationFrame` clock. It notifies
subscribers when the visible token or the status changes. They draw to a canvas or
write to refs. Do not call `setState` for each token.

## Rules

- Content behind a notice is not in the page until the reader acknowledges it.
  Do not mount it hidden.
- Files with `"synthetic": true` keep their banner and their "authored" labels.
- The research-instrument notice and the 988 line stay in the footer of every page.
