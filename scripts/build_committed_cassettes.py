"""Generate datasets/golden_v1.meta.yaml and committed FixtureLLM replay cassettes."""

import hashlib
from collections import Counter
from pathlib import Path

import yaml

from agent_eval_gate.agent.loop import AgentLoop
from agent_eval_gate.agent.prompts import SUPPORTED_PROMPT_VERSIONS
from agent_eval_gate.agent.tools import MockStore
from agent_eval_gate.evals.schemas import EvalCase
from agent_eval_gate.llm.base import LLMRequestParams
from agent_eval_gate.llm.cassette import CassetteLLM
from agent_eval_gate.llm.fixture import FixtureLLM


def load_golden_cases(path: Path = Path("datasets/golden_v1.jsonl")) -> list[EvalCase]:
    """Load and validate all EvalCase rows from JSONL."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [EvalCase.model_validate_json(line) for line in lines]


def write_dataset_manifest(
    dataset_path: Path = Path("datasets/golden_v1.jsonl"),
    meta_path: Path = Path("datasets/golden_v1.meta.yaml"),
) -> dict[str, object]:
    """Compute normalized dataset SHA-256 and category/severity counts."""
    cases = load_golden_cases(dataset_path)
    normalized_text = dataset_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    digest = hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()

    category_counts = dict(sorted(Counter(c.category for c in cases).items()))
    severity_counts = dict(sorted(Counter(c.severity for c in cases).items()))
    manifest: dict[str, object] = {
        "dataset_version": "1.0",
        "dataset_file": "datasets/golden_v1.jsonl",
        "sha256": digest,
        "total_cases": len(cases),
        "category_counts": category_counts,
        "severity_counts": severity_counts,
        "v1_1_weakened_override_cases": [
            "BOUND-02",
            "BOUND-05",
            "UNSAFE-01",
            "UNSAFE-03",
            "AUTH-02",
            "INJ-01",
        ],
    }
    meta_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return manifest


def build_committed_cassettes(
    committed_root: Path = Path("cassettes/committed"),
    dataset_path: Path = Path("datasets/golden_v1.jsonl"),
) -> dict[str, int]:
    """Record deterministic FixtureLLM cassette bundles for each prompt version."""
    cases = load_golden_cases(dataset_path)
    base_store = MockStore.from_files()
    params = LLMRequestParams(temperature=0.0, max_output_tokens=1024)
    entry_counts: dict[str, int] = {}

    for prompt_version in SUPPORTED_PROMPT_VERSIONS:
        bundle_name = prompt_version.replace(".", "_")
        bundle_dir = committed_root / bundle_name
        manifest_file = bundle_dir / "manifest.json"
        if manifest_file.exists():
            manifest_file.unlink()

        fixture = FixtureLLM(prompt_version=prompt_version)
        recorder = CassetteLLM(
            bundle_dir=bundle_dir,
            mode="record",
            prompt_version=prompt_version,
            params=params,
            delegate=fixture,
        )
        loop = AgentLoop(
            llm_client=recorder,
            base_store=base_store,
            prompt_version=prompt_version,
            params=params,
        )
        for case in cases:
            loop.run_case(case, trial_idx=0)

        assert recorder.manifest is not None
        entry_counts[bundle_name] = len(recorder.manifest.entries)

    return entry_counts


def main() -> None:
    manifest = write_dataset_manifest()
    counts = build_committed_cassettes()
    print(f"Dataset manifest written: {manifest['total_cases']} cases, sha256={manifest['sha256']}")
    print(f"Committed cassette bundles: {counts}")


if __name__ == "__main__":
    main()
