"""Check the actual Actions preview boundaries without using any live account."""
import os
from pathlib import Path
import subprocess
import tempfile
from textwrap import dedent


WORKFLOW = (Path(__file__).resolve().parents[2] / ".github/workflows/multi_user.yml").read_text(encoding="utf-8")


def test_previews_skip_shared_collection_and_persistent_actions():
    assert "github.event.inputs.dry_run || vars.MULTI_USER_DRY_RUN || 'true'" in WORKFLOW
    assert "fromJSON(needs.gate.outputs.dry_run == 'false' && '[0, 1]' || '[0]')" in WORKFLOW
    guarded = []
    for step in WORKFLOW.split("      - name: ")[1:]:
        if any(marker in step for marker in (
            "actions/cache@", "actions/upload-artifact@", "actions/download-artifact@", "--collect-local-only",
        )):
            assert "if: needs.gate.outputs.dry_run == 'false'" in step
            guarded.append(step.splitlines()[0])
    assert len(guarded) == 5


def test_shard_shell_uses_preview_only_flags_and_retains_live_flags():
    # Exercise the actual Bash array expansion with a stub, never the worker.
    shell = "bash"
    if os.name == "nt":
        shell = str(Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe")
        if not Path(shell).exists():
            return  # Bash is required on the workflow's Ubuntu runner only.
    step = WORKFLOW.split("- name: Run shard", 1)[1]
    assert "DRY_RUN: ${{ needs.gate.outputs.dry_run }}" in step
    script = dedent(step.split("run: |", 1)[1])
    script = script.replace("${{ matrix.shard }}", "0").replace("${{ strategy.job-total }}", "1")
    assert "TARGET_USER: " not in WORKFLOW and "jq -r" in script
    stub = """set -eu
jq() { printf '%s' 'target user'; }
python() {
    if [ "$1" = "-m" ]; then cat; else printf '%s\\n' "$@"; fi
}
"""
    for dry, skip, expected in [
        ("true", "", ["--dry-run"]),
        ("", "", ["--dry-run"]),
        ("true", "true", ["--dry-run", "--local-jobs-file", "./no-local-jobs.json"]),
        ("false", "", ["--local-jobs-file", "data/local_jobs.json"]),
    ]:
        with tempfile.TemporaryDirectory() as tmp:
            env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT") if key in os.environ}
            env.update(DRY_RUN=dry, SKIP_LOCAL_COLLECTION=skip, GITHUB_EVENT_PATH="event.json",
                       SKIP_DUE="true", MANUAL="true", ADMIN_OVERRIDE="false", RUNNER_TEMP=".")
            result = subprocess.run([shell, "-c", stub + script], cwd=tmp, env=env, text=True,
                                    capture_output=True, timeout=10, check=True)
            assert result.stdout.splitlines() == [
                "multi_user_runner.py", *expected, "--user-id", "target user", "--skip-due-check",
                "--manual", "--shard-index", "0", "--shard-count", "1",
            ]
            if skip:
                assert (Path(tmp) / "no-local-jobs.json").read_text().strip() == "[]"
