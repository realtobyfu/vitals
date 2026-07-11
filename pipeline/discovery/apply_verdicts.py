"""Apply drafted verdicts (out/draft_verdicts.json) onto the stage-2 review sheets.

    python -m pipeline.discovery.apply_verdicts

Verdict provenance stays visible: notes are prefixed "draft (agent):" until a
human edits them. Rows not covered by the draft file remain UNREVIEWED.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"


def main() -> None:
    drafts = json.loads((OUT / "draft_verdicts.json").read_text())
    for concept, verdicts in drafts.items():
        if concept.startswith("$"):
            continue
        path = OUT / f"{concept}.review.json"
        sheet = json.loads(path.read_text())
        applied = 0
        for row in sheet["rows"]:
            v = verdicts.get(str(row["index"]))
            if v:
                row["verdict"], note = v
                row["reviewNote"] = f"draft (agent): {note}"
                applied += 1
        path.write_text(json.dumps(sheet, indent=2, ensure_ascii=False) + "\n")
        keeps = sum(1 for r in sheet["rows"] if r["verdict"] == "KEEP")
        print(f"{concept}: {applied} verdicts applied, {keeps} KEEP")


if __name__ == "__main__":
    main()
