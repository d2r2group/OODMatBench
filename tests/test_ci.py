"""Tests of the submission workflow: `oodmatbench.ci`, `.github/workflows/` and the contributor
docs."""

import io
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from oodmatbench import catalog, ci, cli, metadata, scoring

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.mark.parametrize(
    "paths",
    [
        ["models/Zeta/metadata.yml", "models/Zeta/predictions/jdft2d/random.csv.gz"],
        ["models/Zeta/metadata.yml", "", "  models/Zeta/metadata.yml  "],  # blanks, duplicates
        ["models/Zeta/old.yml", "models/Zeta/README.md"],  # a rename within the model
    ],
)
def test_submitted_model(paths: list[str]) -> None:
    assert ci.submitted_model(paths) == ("Zeta", [])


@pytest.mark.parametrize(
    ("paths", "problem"),
    [
        ([], "changes no file"),
        (["models/Zeta/metadata.yml", "oodmatbench/scoring.py"], "oodmatbench/scoring.py"),
        (["models/Zeta/metadata.yml", ".github/workflows/x.yml"], ".github/workflows/x.yml"),
        (["models/Zeta"], "also changes models/Zeta"),  # a file, not a directory
        (["models//x"], "also changes models//x"),
        (["models/Zeta/metadata.yml", "models/Eta/metadata.yml"], "changes models/ Eta, Zeta"),
        (["models/-x/metadata.yml"], "model name '-x'"),
        (["models/a b/metadata.yml"], "model name 'a b'"),
        (["models/coGN/metadata.yml"], "coGN is a catalog model"),
    ],
)
def test_submitted_model_problems(paths: list[str], problem: str) -> None:
    name, problems = ci.submitted_model(paths)
    assert name is None and any(problem in p for p in problems), problems


def test_every_catalog_model_is_refused() -> None:
    for m in catalog.MODELS:
        assert ci.submitted_model([f"models/{m}/metadata.yml"])[0] is None
        assert ci.submitted_model([f"models/{m.upper()}/metadata.yml"])[0] is None


def test_merged_models_are_protected_case_insensitively() -> None:
    existing = [*catalog.MODELS, "Zeta"]
    name, problems = ci.submitted_model(["models/zeta/metadata.yml"], existing)
    assert name is None and "differs only in letter case from models/Zeta/" in problems[0]
    assert ci.submitted_model(["models/Zeta/metadata.yml"], existing) == ("Zeta", [])
    assert ci.update_note("Zeta", existing) is not None  # an update, labelled
    assert ci.update_note("Eta", existing) is None


def test_model_command_labels_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    models = tmp_path / "models"
    monkeypatch.setattr(scoring, "discover_models", lambda d: ["coGN", "Zeta"] * (d == models))
    problems, notes = tmp_path / "problems.txt", tmp_path / "notes.txt"
    args = ["model", "--problems", str(problems), "--notes", str(notes), "--models", str(models)]
    monkeypatch.setattr("sys.stdin", io.StringIO("models/Zeta/metadata.yml\n"))
    assert ci.main(args) == 0
    assert (
        capsys.readouterr().out == "Zeta\n" and "Update of a merged submission" in notes.read_text()
    )
    notes.unlink()
    monkeypatch.setattr("sys.stdin", io.StringIO("models/ZETA/metadata.yml\n"))
    assert ci.main(args) == 1
    assert "letter case" in problems.read_text() and not notes.exists()
    text = ci.comment(SHA, notes="**Update** x\n", score="## scored\n")
    assert text.splitlines()[1:4] == ["> **Update** x", "", "## scored"]


def test_model_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    problems = tmp_path / "problems.txt"
    monkeypatch.setattr("sys.stdin", io.StringIO("models/Zeta/metadata.yml\n"))
    assert ci.main(["model", "--problems", str(problems)]) == 0
    assert capsys.readouterr().out == "Zeta\n" and not problems.exists()
    monkeypatch.setattr("sys.stdin", io.StringIO("models/Zeta/metadata.yml\nMakefile\n"))
    assert ci.main(["model", "--problems", str(problems)]) == 1
    assert capsys.readouterr().out == ""
    assert problems.read_text().splitlines() == [
        "a submission changes only files under models/<name>/; this pull request also changes "
        "Makefile"
    ]


def test_comment_branches() -> None:
    def title(**kw: Any) -> str:
        text = ci.comment(SHA, **kw)
        assert text.startswith(ci.MARKER + "\n")
        assert f"Checked commit `{SHA[:12]}`" in text
        return text.splitlines()[1]

    assert title(problems="x\n", score="## scored", validate="v") == (
        "## OODMatBench submission check: not run"
    )
    assert title(problems="\n", score="## scored\n", validate="v") == "## scored"
    assert (
        title(validate="ok", score_log="boom") == "## OODMatBench submission check: scoring failed"
    )
    assert title(validate="Zeta: 1 problem\n- x") == (
        "## OODMatBench submission check: validation failed"
    )
    assert title() == "## OODMatBench submission check: did not finish"
    assert "([workflow run](https://x/runs/1))" in ci.comment(SHA, run_url="https://x/runs/1")


def test_comment_quotes_logs_safely() -> None:
    text = ci.comment(SHA, validate="a ```` b\n")
    assert "`````text\na ```` b\n`````" in text  # the fence outlasts any backtick run
    long = ci.comment(SHA, validate="x" * (ci.MAX_LOG_CHARS + 10))
    assert "[... cut, see the workflow log]" in long
    assert len(ci.comment(SHA, score="y" * 70_000)) < cli.MAX_COMMENT_CHARS + 100


def test_comment_command(tmp_path: Path) -> None:
    (tmp_path / "validate.txt").write_text("Zeta: 1 problem\n- metadata.yml: bad\n")
    out = tmp_path / "comment" / "comment.md"
    args = ["comment", "--sha", SHA, "--out", str(out)]
    missing = ["--problems", str(tmp_path / "none.txt"), "--score", str(tmp_path / "none.md")]
    assert ci.main([*args, *missing, "--validate", str(tmp_path / "validate.txt")]) == 0
    assert "- metadata.yml: bad" in out.read_text()


def _workflow(name: str) -> dict[Any, Any]:
    doc: dict[Any, Any] = yaml.safe_load((WORKFLOWS / name).read_text())
    doc["on"] = doc.pop(True)  # YAML 1.1 reads the key `on` as true
    return doc


def test_validate_workflow() -> None:
    wf = _workflow("validate-submission.yml")
    assert wf["on"] == {"pull_request_target": {"paths": ["models/**"]}}
    assert wf["permissions"] == {"contents": "read", "pull-requests": "write"}
    steps = wf["jobs"]["score"]["steps"]
    assert steps[0]["uses"].startswith("actions/checkout@")
    assert steps[0]["with"]["ref"] == "${{ github.event.pull_request.base.sha }}"
    assert steps[0]["with"]["persist-credentials"] is False
    script = "\n".join(s.get("run", "") for s in steps)
    for command in (
        "uv sync --locked --no-default-groups",
        "python -m oodmatbench.ci model",
        'oodmatbench validate "models/$MODEL"',
        'oodmatbench score "models/$MODEL" --out score',
        "python -m oodmatbench.ci comment",
    ):
        assert command in script
    # untrusted values reach the scripts through env only, never `${{ }}` inside a script
    for s in steps:
        assert "${{" not in s.get("run", ""), s.get("name")
    # the job posts the comment itself: no artifact handoff to a second workflow
    poster = next(s for s in steps if s.get("uses", "").startswith("actions/github-script@"))
    assert f"const MARKER = '{ci.MARKER}';" in poster["with"]["script"]
    assert "pr.head.sha !== process.env.HEAD_SHA" in poster["with"]["script"]
    assert not (WORKFLOWS / "comment-submission.yml").exists()


def test_validate_workflow_runs_nothing_from_the_pull_request() -> None:
    """With pull_request_target the job holds a write token, so no step may execute a file of the
    pull request: the PR's files enter only via `git checkout FETCH_HEAD -- "models/$MODEL"`,
    after the install, and every later command is a base `oodmatbench` entry point."""
    steps = _workflow("validate-submission.yml")["jobs"]["score"]["steps"]
    checkouts = [s for s in steps if s.get("uses", "").startswith("actions/checkout@")]
    assert checkouts == [steps[0]]  # the base commit only
    runs = [s.get("run", "") for s in steps]
    (copy,) = [i for i, r in enumerate(runs) if "FETCH_HEAD" in r and "git checkout" in r]
    checkout_lines = [line.strip() for line in runs[copy].splitlines() if "git checkout" in line]
    assert checkout_lines == ['git checkout FETCH_HEAD -- "models/$MODEL"']
    assert runs.index("uv sync --locked --no-default-groups") < copy
    for i, run in enumerate(runs):
        commands = re.findall(r"\buv\b[^\n]*", run)
        assert all(c.startswith("uv run --no-sync ") or i < copy for c in commands), commands
        if i > copy:
            for c in commands:
                assert re.match(r"uv run --no-sync (oodmatbench |python -m oodmatbench\.ci )", c), c
        # no shell, interpreter, make or npm run on a path the pull request could provide
        assert not re.search(r"\b(make|npm|npx|bash|sh|source|python3?)\s+[^-]*models/", run), run
    uses = [s.get("uses", "") for s in steps]
    assert not any(u.startswith("actions/cache") for u in uses)
    setup_uv = next(s for s in steps if s.get("uses", "").startswith("astral-sh/setup-uv@"))
    assert setup_uv["with"]["enable-cache"] is False


def _runs(job: dict[Any, Any]) -> list[str]:
    return [s["run"] for s in job["steps"] if "run" in s]


def test_test_workflow() -> None:
    wf = _workflow("test.yml")
    assert wf["on"]["push"] == {"branches": ["main"]}
    assert wf["on"]["pull_request"] == {"paths-ignore": ["models/**"]}  # submissions: see above
    assert wf["permissions"] == {"contents": "read"}
    jobs = wf["jobs"]
    assert "make check" in _runs(jobs["check"])
    site = jobs["site"]
    assert site["env"]["BASE_PATH"] == "/OODMatBench"
    assert [r for r in _runs(site) if r.startswith("make ")] == ["make sitecheck", "make sitesmoke"]


def test_deploy_workflow() -> None:
    wf = _workflow("deploy-site.yml")
    assert wf["on"]["push"] == {"branches": ["main"]}
    assert wf["permissions"] == {"contents": "read"}
    build, deploy = wf["jobs"]["build"], wf["jobs"]["deploy"]
    assert build["if"] == "github.event.repository.name == 'OODMatBench'"  # public repo only
    assert [r for r in _runs(build) if r.startswith("make ")] == ["make results", "make site"]
    (site,) = [s for s in build["steps"] if s.get("run") == "make site"]
    assert site["env"]["BASE_PATH"] == "${{ steps.pages.outputs.base_path }}"
    assert deploy["needs"] == "build"
    assert deploy["permissions"] == {"pages": "write", "id-token": "write"}
    assert deploy["steps"][-1]["uses"].startswith("actions/deploy-pages@")
    # the regenerated results/ are committed only after the deploy succeeded
    commit = wf["jobs"]["commit-results"]
    assert commit["needs"] == "deploy"
    assert commit["permissions"] == {"contents": "write"}
    drop, script = _runs(commit)
    assert drop == "rm -rf results"
    assert "git add -A results" in script and "git push origin HEAD:main" in script
    assert script.index('!= "$GITHUB_SHA"') < script.index("git push")


@pytest.mark.parametrize("name", sorted(p.name for p in WORKFLOWS.glob("*.yml")))
def test_actions_are_pinned_to_commit_shas(name: str) -> None:
    text = (WORKFLOWS / name).read_text()
    uses = re.findall(r"uses:\s*(\S+)", text)
    assert uses
    for u in uses:
        assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", u), u


def test_contributing_example_metadata_is_a_valid_submission() -> None:
    text = (ROOT / "CONTRIBUTING.md").read_text()
    (block,) = re.findall(r"```yaml\n(.*?)```", text, re.S)
    meta = yaml.safe_load(block)
    metadata.validate(meta, meta["name"], submission=True)
