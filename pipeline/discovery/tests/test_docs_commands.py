"""Commands in the pipeline docs must exist, with the flags the docs give them.

Reads source text only: the Modal runners and the GPU stages import packages
that are not installed here.
"""
from __future__ import annotations

import ast
import re

import pytest

from pipeline.discovery.summarize import REPO

DOCS = [
    "pipeline/discovery/README.md",
    "pipeline/discovery/RUNBOOK.md",
    "pipeline/discovery/INKLING.md",
    "pipeline/evals/README.md",
]
COMMAND = re.compile(r"(?:modal run (?P<file>\S+\.py)|python3? -m (?P<module>pipeline\.[\w.]+))(?P<args>[^\n`]*)")


def defined_flags(source: str) -> set[str]:
    """--flags from add_argument() calls, or from a Modal local_entrypoint."""
    flags = set()
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            flags |= {a.value for a in node.args
                      if isinstance(a, ast.Constant) and str(a.value).startswith("--")}
        if isinstance(node, ast.FunctionDef) and any(
                "local_entrypoint" in ast.unparse(d) for d in node.decorator_list):
            flags |= {"--" + a.arg.replace("_", "-") for a in node.args.args}
    return flags


def problems(text: str) -> tuple[int, list[str]]:
    """How many commands were found, and what is wrong with them."""
    found, bad = 0, []
    for m in COMMAND.finditer(re.sub(r"\\\n\s*", " ", text)):
        found += 1
        rel = m["file"] or m["module"].replace(".", "/") + ".py"
        path = REPO / rel
        if not path.is_file():
            bad.append(f"{rel} does not exist")
            continue
        args = m["args"].split("#")[0]
        used = set(re.findall(r"(?<!\S)--[\w-]+", args))
        bad += [f"{rel} has no {flag}" for flag in sorted(used - defined_flags(path.read_text()))]
    return found, bad


@pytest.mark.parametrize("doc", DOCS)
def test_documented_commands_exist(doc):
    found, bad = problems((REPO / doc).read_text())
    assert found, f"no commands found in {doc}"
    assert not bad, f"{doc}: {bad}"


def test_the_check_catches_a_wrong_flag_and_a_wrong_file():
    wrong_flag = ("modal run pipeline/discovery/modal_run.py --concept x \\\n"
                  "    --stage causal\n")
    assert problems(wrong_flag) == (1, ["pipeline/discovery/modal_run.py has no --stage"])
    assert problems("python -m pipeline.discovery.nope --x") == (
        1, ["pipeline/discovery/nope.py does not exist"])
