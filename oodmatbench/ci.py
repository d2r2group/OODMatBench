"""Helpers of the submission workflow (`.github/workflows/validate-submission.yml`).

The workflow runs the scoring code of the pull request's base commit on the submitted
`models/<name>/` alone, so these helpers only read file lists and the outputs of `oodmatbench
validate` / `score`; they never run anything from the pull request.

- `python -m oodmatbench.ci model --problems FILE [--notes FILE] [--models DIR] < changed.txt`:
  the changed paths of a pull request (one per line, both sides of a rename) must all lie under
  one `models/<name>/` with a valid name (`metadata.NAME_PATTERN`) that is no catalog model and
  differs from every model of the base's `models/` (`scoring.discover_models`) other than itself
  by more than letter case. Prints the name, and writes a note to `--notes` if the pull request
  updates a merged submission; otherwise writes one problem per line to `--problems` and exits 1.
- `python -m oodmatbench.ci comment --sha SHA --out FILE [--problems F] [--notes F]
  [--validate F] [--score F] [--score-log F] [--run-url URL]`: the sticky PR comment (`MARKER`
  first, then the notes) from whichever of these outputs exist, in this order: the path problems,
  the scoring comment (`score --out`), the log of a failed scoring (written only after validation
  passed), the output of a failed validation, else a note that the check did not finish.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Collection, Iterable
from pathlib import Path

from oodmatbench import catalog, cli, scoring
from oodmatbench.metadata import NAME_PATTERN

MARKER = "<!-- oodmatbench-submission -->"  # finds the comment to update on the next push
MAX_LOG_CHARS = 20_000  # validation/scoring output quoted in a comment, kept from its start


def submitted_model(
    paths: Iterable[str], existing: Collection[str] = ()
) -> tuple[str | None, list[str]]:
    """The model a pull request submits, from the paths it changes and the models already in the
    base's `models/` (`existing`), and the problems with them (module docstring); the name is None
    if there is any problem."""
    paths = sorted({p.strip() for p in paths if p.strip()})
    if not paths:
        return None, ["the pull request changes no file"]
    names: set[str] = set()
    outside = []
    for p in paths:
        parts = p.split("/")
        if len(parts) >= 3 and parts[0] == "models" and all(parts[1:]):
            names.add(parts[1])
        else:
            outside.append(p)
    problems = []
    if outside:
        problems.append(
            "a submission changes only files under models/<name>/; this pull request also "
            "changes " + ", ".join(outside)
        )
    if len(names) > 1:
        problems.append(
            "a submission adds one model; this pull request changes models/ "
            + ", ".join(sorted(names))
        )
    for name in sorted(names):
        if not re.fullmatch(NAME_PATTERN, name):
            problems.append(
                f"model name {name!r}: letters, digits and . _ + - only, starting with a letter "
                "or digit, at most 64 characters"
            )
        elif name.lower() in {m.lower() for m in catalog.MODELS}:
            problems.append(f"{name} is a catalog model: only maintainers change it")
        else:
            # case variants collide on case-insensitive file systems (macOS, Windows)
            clash = sorted(m for m in existing if m != name and m.lower() == name.lower())
            if clash:
                problems.append(
                    f"model name {name!r} differs only in letter case from models/{clash[0]}/, "
                    "already on the leaderboard"
                )
    if problems:
        return None, problems
    (name,) = names
    return name, []


def update_note(name: str, existing: Collection[str]) -> str | None:
    """The comment's note if the pull request changes `models/<name>/` of a merged submission."""
    if name not in existing:
        return None
    return (
        f"**Update of a merged submission:** this pull request changes `models/{name}/`, which is "
        "already on the leaderboard."
    )


def _read(path: Path | None) -> str | None:
    return path.read_text() if path is not None and path.is_file() else None


def _fenced(text: str) -> str:
    """`text` (cut to `MAX_LOG_CHARS`) in a code block whose fence no backtick run in it closes."""
    if len(text) > MAX_LOG_CHARS:
        text = text[:MAX_LOG_CHARS] + "\n[... cut, see the workflow log]\n"
    longest = max((len(r) for r in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text.rstrip()}\n{fence}"


def comment(
    sha: str,
    *,
    problems: str | None = None,
    notes: str | None = None,
    validate: str | None = None,
    score: str | None = None,
    score_log: str | None = None,
    run_url: str | None = None,
) -> str:
    """The PR comment from the outputs a workflow run produced (module docstring)."""
    if problems and problems.strip():
        lines = [p for p in problems.splitlines() if p.strip()]
        body = "\n".join(
            [
                "## OODMatBench submission check: not run",
                "",
                *(f"- {p}" for p in lines),
                "",
                "The scoring code is that of the target branch; a submission changes only its "
                "own `models/<name>/` directory (see CONTRIBUTING.md).",
            ]
        )
    elif score is not None:
        body = score.rstrip()
    elif score_log is not None:  # validation passed (the workflow scores only then)
        body = "\n".join(
            [
                "## OODMatBench submission check: scoring failed",
                "",
                _fenced(score_log),
                "",
                "Run `uv run oodmatbench score models/<name>` locally to reproduce.",
            ]
        )
    elif validate is not None:
        body = "\n".join(
            [
                "## OODMatBench submission check: validation failed",
                "",
                _fenced(validate),
                "",
                "Run `uv run oodmatbench validate models/<name>` locally to reproduce.",
            ]
        )
    else:
        body = "## OODMatBench submission check: did not finish\n\nSee the workflow run."
    if notes and notes.strip():
        body = "\n".join(f"> {n}" for n in notes.splitlines() if n.strip()) + "\n\n" + body
    footer = f"Checked commit `{sha[:12]}`" + (f" ([workflow run]({run_url}))" if run_url else "")
    text = f"{MARKER}\n{body}\n\n---\n{footer}. This comment is updated on every push.\n"
    if len(text) > cli.MAX_COMMENT_CHARS:  # GitHub rejects longer comments
        text = text[: cli.MAX_COMMENT_CHARS] + "\n\n[... cut, see the workflow run]\n"
    return text


def main(argv: list[str] | None = None) -> int:
    """Entry point of `python -m oodmatbench.ci`; returns the exit code."""
    p = argparse.ArgumentParser(prog="python -m oodmatbench.ci", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("model", help="the submitted model from changed paths on stdin")
    m.add_argument("--problems", type=Path, required=True, help="written if the paths break a rule")
    m.add_argument("--notes", type=Path, help="written if the pull request updates a submission")
    m.add_argument(
        "--models", type=Path, default=scoring.DEFAULT_MODELS, help="the base's models directory"
    )
    c = sub.add_parser("comment", help="assemble the PR comment")
    c.add_argument("--sha", required=True, help="the pull request's head commit")
    c.add_argument("--out", type=Path, required=True)
    for opt in ("--problems", "--notes", "--validate", "--score", "--score-log"):
        c.add_argument(opt, type=Path, help="used if the file exists")
    c.add_argument("--run-url")
    args = p.parse_args(argv)

    if args.command == "model":
        existing = scoring.discover_models(args.models)
        name, problems = submitted_model(sys.stdin.read().splitlines(), existing)
        if name is None:
            args.problems.write_text("".join(f"{x}\n" for x in problems))
            print("\n".join(problems), file=sys.stderr)
            return 1
        note = update_note(name, existing)
        if note is not None and args.notes is not None:
            args.notes.write_text(note + "\n")
        print(name)
        return 0
    text = comment(
        args.sha,
        problems=_read(args.problems),
        notes=_read(args.notes),
        validate=_read(args.validate),
        score=_read(args.score),
        score_log=_read(args.score_log),
        run_url=args.run_url,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
