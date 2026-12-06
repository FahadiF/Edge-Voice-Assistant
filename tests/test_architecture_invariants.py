"""Structural architecture-invariant tests enforcing ADR-010 (and Amendment M4).

Mirrors `test_offline_invariant.py`: architecture rules live in executable AST
tests with negative controls, not only in prose.
"""

from __future__ import annotations

import ast
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parent.parent / "src" / "eva"

# Core domain package must remain independent of all other `eva.*` packages.
# Any intentional exception is listed explicitly and audited for staleness.
_CORE_IMPORT_ALLOWLIST: dict[str, set[str]] = {
    "core/provenance.py": {"eva.hardware"},
}

# Peer AI-pipeline subsystems must never point laterally at each other (ADR-010).
_AI_PEER_SUBSYSTEMS = frozenset({"vad", "asr", "llm", "tts"})

# Concrete adapter modules that must never be imported outside their own package
# by core layers (`core`, `conversation`, `server`, or sibling subsystems).
_CONCRETE_ADAPTER_MODULES = frozenset(
    {
        "eva.vad.silero",
        "eva.asr.fasterwhisper",
        "eva.llm.llamacpp",
        "eva.llm.openai_compat",
        "eva.tts.kokoro",
        "eva.embedding.minilm",
    }
)

_ADAPTER_FREE_LAYERS = frozenset(
    {"core", "conversation", "server", "vad", "asr", "llm", "tts", "memory", "embedding"}
)


def _extract_eva_imports(source: str) -> list[str]:
    """Return every `eva.*` module imported anywhere in *source* (top-level or local)."""
    tree = ast.parse(source)
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "eva" or alias.name.startswith("eva."):
                    found.append(alias.name)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and (node.module == "eva" or node.module.startswith("eva."))
        ):
            found.append(node.module)
    return found


def _find_lateral_peer_violations(pkg: str, imports: list[str]) -> list[str]:
    if pkg not in _AI_PEER_SUBSYSTEMS:
        return []
    violations: list[str] = []
    for mod in imports:
        parts = mod.split(".")
        if len(parts) >= 2 and parts[1] in _AI_PEER_SUBSYSTEMS and parts[1] != pkg:
            violations.append(mod)
    return violations


def _find_adapter_leak_violations(pkg: str, imports: list[str]) -> list[str]:
    if pkg not in _ADAPTER_FREE_LAYERS:
        return []
    own_prefix = f"eva.{pkg}."
    violations: list[str] = []
    for mod in imports:
        if mod.startswith(own_prefix):
            continue
        if any(
            mod == adapter or mod.startswith(f"{adapter}.") for adapter in _CONCRETE_ADAPTER_MODULES
        ):
            violations.append(mod)
    return violations


class TestADR010DependencyDirection:
    def test_core_imports_no_other_eva_packages(self) -> None:
        violations: dict[str, list[str]] = {}
        for path in sorted((_SRC_ROOT / "core").rglob("*.py")):
            rel = path.relative_to(_SRC_ROOT).as_posix()
            allowed = _CORE_IMPORT_ALLOWLIST.get(rel, set())
            bad = [
                mod
                for mod in _extract_eva_imports(path.read_text(encoding="utf-8"))
                if not mod.startswith("eva.core")
                and mod != "eva"
                and not any(mod == a or mod.startswith(f"{a}.") for a in allowed)
            ]
            if bad:
                violations[rel] = sorted(set(bad))
        assert not violations, f"eva.core must not depend on outer packages: {violations}"

    def test_core_allowlist_has_no_stale_entries(self) -> None:
        stale: dict[str, set[str]] = {}
        for rel, expected_prefixes in _CORE_IMPORT_ALLOWLIST.items():
            path = _SRC_ROOT / rel
            assert path.is_file(), f"allowlisted file no longer exists: {rel}"
            imports = _extract_eva_imports(path.read_text(encoding="utf-8"))
            missing = {
                prefix
                for prefix in expected_prefixes
                if not any(m == prefix or m.startswith(f"{prefix}.") for m in imports)
            }
            if missing:
                stale[rel] = missing
        assert not stale, f"stale entries in _CORE_IMPORT_ALLOWLIST: {stale}"

    def test_ai_subsystems_never_import_each_other_laterally(self) -> None:
        violations: dict[str, list[str]] = {}
        for pkg in sorted(_AI_PEER_SUBSYSTEMS):
            for path in sorted((_SRC_ROOT / pkg).rglob("*.py")):
                rel = path.relative_to(_SRC_ROOT).as_posix()
                bad = _find_lateral_peer_violations(
                    pkg, _extract_eva_imports(path.read_text(encoding="utf-8"))
                )
                if bad:
                    violations[rel] = sorted(set(bad))
        assert not violations, (
            f"ADR-010 forbids lateral imports between VAD/ASR/LLM/TTS: {violations}"
        )

    def test_core_layers_never_import_concrete_adapters(self) -> None:
        violations: dict[str, list[str]] = {}
        for pkg in sorted(_ADAPTER_FREE_LAYERS):
            for path in sorted((_SRC_ROOT / pkg).rglob("*.py")):
                rel = path.relative_to(_SRC_ROOT).as_posix()
                bad = _find_adapter_leak_violations(
                    pkg, _extract_eva_imports(path.read_text(encoding="utf-8"))
                )
                if bad:
                    violations[rel] = sorted(set(bad))
        assert not violations, (
            f"ADR-010 forbids importing concrete adapters in core layers: {violations}"
        )

    def test_negative_control_catches_forbidden_imports(self) -> None:
        """Prove the AST guards actually fail when a forbidden import is injected."""
        dirty_lateral = "from eva.asr.base import ASREngine\n"
        assert _find_lateral_peer_violations("tts", _extract_eva_imports(dirty_lateral)) == [
            "eva.asr.base"
        ]

        dirty_adapter = "from eva.llm.llamacpp import LlamaCppLLM\n"
        assert _find_adapter_leak_violations(
            "conversation", _extract_eva_imports(dirty_adapter)
        ) == ["eva.llm.llamacpp"]
