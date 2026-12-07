#!/usr/bin/env python3
"""Source-only migration seed; no checkout mutation, network, or experiment execution."""
import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path, PurePosixPath

PIN = "e904f27106b94ff8502b6895af230da17374f718"
SOURCE_REPO = "mohanwugupta/Contexts-FTT-Tiny-RNN"
CORE = (
    "experiments/cloud_open_research_v1/",
    "experiments/cloud_development_search_v1/",
    "experiments/cloud_role_runner_v1/",
    "experiments/lab_tools_v1/",
    "experiments/worker_isolation_preflight_v1/",
)
COMPAT = (
    "experiments/srn_behavior_discovery_v2/",
    "experiments/srn_human_matched_v1/",
    "experiments/srn_scaffolding_ab_v1/",
    "experiments/known_result_benchmark_v1/",
    "research_search/",
)
TEST_GROUPS = (
    "cloud_open_research_v1", "cloud_development_search_v1", "cloud_role_runner_v1",
    "analysis_owner_v1", "decision_loop_v1", "focused_prompts_v1", "scientific_skills_v1",
    "question_fidelity_v1", "operational_hardening_v1", "saved_analysis_tools_v1",
    "analysis_efficiency_v1", "evidence_delivery_v1", "evidence_tables_v1",
    "cloud_research_records_v1", "scientific_decisions_v1", "worker_isolation_preflight_v1",
    "role_recovery_v1", "job_operations_v1", "lab_tools_v1",
)
EXACT = {
    "scripts/lab", "pyproject.toml", "pytest.ini", "requirements.lock", "requirements.txt",
    "DECISION_LOOP.md", "FOCUSED_PROMPTS.md", "EFFICIENCY.md", "QUESTION_FIDELITY.md",
    "SAVED_ANALYSIS_TOOLS.md", "OPERATIONAL_HARDENING.md", "COMPANION_DRAIN_REPAIR.md",
    "experiments/lab_tools_v1/contracts.json", "experiments/lab_tools_v1/experiment.schema.json",
}
SKILL_DIR = "docs/cloud_open_research_v1/scientific_skills_v1/"
DENY = {"data", "outputs", "results", "artifacts", "archive", "checkpoints", "replies",
        "research_records", "open_rounds", "heldout", "vault", "credentials", "auth", ".git",
        "__pycache__", ".venv"}

def git(source, *args):
    return subprocess.check_output(["git", "-C", str(source), *args])

def safe_source(path):
    p = PurePosixPath(path)
    return not p.is_absolute() and not set(p.parts).intersection(DENY | {".."}) and not any(
        part.startswith(".") for part in p.parts
    )

def select(path):
    if not safe_source(path):
        return None
    if path in EXACT or (path.startswith(SKILL_DIR) and path.endswith("/SKILL.md")):
        return "explicit support"
    if path.endswith(".py"):
        if path.startswith(CORE): return "core"
        if path.startswith(COMPAT): return "legacy compatibility (host only)"
        if any(path.startswith("tests/" + t + "/") for t in TEST_GROUPS):
            return "offline regression source (host only)"
    return None

def module_name(path):
    p = path.removeprefix("src/").removesuffix(".py").replace("/", ".")
    return p.removesuffix(".__init__")

def imports(path, raw):
    """Static imports only; runtime/dynamic paths need human verification."""
    try:
        tree = ast.parse(raw, filename=path)
    except (SyntaxError, UnicodeError):
        return set(), False
    mod = module_name(path)
    package = mod if path.endswith("/__init__.py") else mod.rpartition(".")[0]
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            stem = node.module or ""
            if node.level:
                parts = package.split(".") if package else []
                keep = len(parts) - node.level + 1
                if keep < 0: continue
                stem = ".".join(parts[:keep] + ([stem] if stem else []))
            if stem:
                names.add(stem)
                names.update(stem + "." + a.name for a in node.names if a.name != "*")
    return names, True

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args()
    source, dest = args.source.resolve(), args.destination.resolve()
    if dest.exists() or dest.is_relative_to(source) or source.is_relative_to(dest):
        parser.error("Use a fresh destination outside the original checkout")
    if git(source, "rev-parse", PIN).decode().strip() != PIN:
        parser.error("Source commit mismatch")
    records = {}
    for entry in git(source, "ls-tree", "-rz", PIN).split(b"\0"):
        if not entry: continue
        meta, path = entry.split(b"\t", 1)
        mode, kind, oid = meta.decode().split()
        path = path.decode("utf-8")
        if kind == "blob" and mode in {"100644", "100755"} and safe_source(path):
            records[path] = (mode, oid)

    selected = {p: select(p) for p in records if select(p)}
    if not all(any(p.startswith(prefix) for p in selected) for prefix in CORE):
        raise RuntimeError("Pinned core is incomplete")
    # Resolve imports to tracked Python source, not artifacts or private data.
    modules = {}
    for p in records:
        if p.endswith(".py") and not p.startswith(("tests/", "docs/", "benchmarks/")):
            modules.setdefault(module_name(p), []).append(p)
    pending = list(selected)
    seen, content, parse_errors, unresolved_local = set(), {}, [], set()
    while pending:
        path = pending.pop()
        if path in seen: continue
        seen.add(path)
        raw = git(source, "show", PIN + ":" + path)
        content[path] = raw
        if not path.endswith(".py"): continue
        names, valid = imports(path, raw)
        if not valid: parse_errors.append(path)
        for name in sorted(names):
            parts = name.split(".")
            for i in range(1, len(parts) + 1):
                for dep in modules.get(".".join(parts[:i]), []):
                    if dep not in selected:
                        selected[dep] = "static import dependency (review; host only)"
                        pending.append(dep)
            # Missing local import stems are surfaced by import smoke tests; member
            # names of from-imports may be attributes and are not presumed modules.
            if parts[0] in {"experiments", "research_search", "context_sequence"} and not any(
                ".".join(parts[:i]) in modules for i in range(1, len(parts) + 1)
            ):
                unresolved_local.add(name)

    dest.mkdir(parents=True, exist_ok=False)
    manifest = []
    for path in sorted(content):
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content[path])
        mode, oid = records[path]
        if mode == "100755": target.chmod(0o755)
        manifest.append({"path": path, "source_blob": oid, "sha256": hashlib.sha256(content[path]).hexdigest(),
                         "bytes": len(content[path]), "reason": selected[path]})

    (dest / "TRANSFER_MANIFEST.json").write_text(json.dumps({
        "source_repository": SOURCE_REPO, "source_commit": PIN,
        "files": manifest, "parse_errors": parse_errors,
        "possible_unresolved_local_imports": sorted(unresolved_local),
        "limitations": "Static imports only. Dynamic imports, path-based resources, dependency installation and integration are unverified. All copied code and tests are host-side until role visibility is audited."
    }, indent=2) + "\n")
    (dest / ".gitignore").write_text(".venv/\n__pycache__/\n.pytest_cache/\n*.pyc\n.env\n.env.*\n*.sqlite*\n*.pt\n*.pth\n*.ckpt\n*.safetensors\n/work/\n/runs/\n/data/\n/outputs/\n/results/\n/artifacts/\n/private/\n/heldout/\n/vault/\n/auth/\n/credentials/\n")
    (dest / "README.md").write_text("""# Automated neural cognitive discovery

Source-only migration of the autonomous research harness. See TRANSFER_MANIFEST.json for exact upstream provenance. This is a seed checkout, not a verified standalone lab.

Goal: discover neural network models that reproduce cognitive behavioral observations and generalize to new experimental conditions. Reuse the existing controller, role isolation, scientific skills, evidence/decision loop and accounting. Introduce task adapters rather than separate harnesses.

Initial targets: associative blocking, transfer and interference, category learning. Track published, partial, private known and candidate open solution status outside agent-visible task material. Keep reference generators and withheld evaluations external.

Read AGENTS.md before work. No experiments are authorized by migration.
""")
    (dest / "AGENTS.md").write_text("""# Migration rules

Read README.md and TRANSFER_MANIFEST.json. Preserve the pinned source provenance and tests. Legacy compatibility code may contain prior solutions and is host-only; do not expose the full repository to scientific roles. Generalize task-specific assumptions through a narrow adapter. Do not run models, train, restart existing studies, access private heldout material or change accounting without explicit authorization. Never inspect or copy credentials or auth homes/logs. Query scientific SQLite only in read-only mode. Use isolated synthetic/offline tests first, preserve failures, and report missing dependencies rather than inventing validation. Fresh Git history is not fresh resource allowance.
""")
    print(json.dumps({"destination": str(dest), "files": len(manifest),
                      "bytes": sum(x["bytes"] for x in manifest),
                      "parse_errors": parse_errors, "possible_unresolved_local_imports": sorted(unresolved_local)}, indent=2))

if __name__ == "__main__":
    main()
