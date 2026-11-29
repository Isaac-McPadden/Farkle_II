# src/farkle/orchestration/run_contexts.py
"""Run-context helpers for root and root-pair orchestration workflows."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, cast

from farkle.analysis.stage_registry import StageLayout, resolve_root_pair_stage_layout
from farkle.config import AppConfig, assign_config_sha, compute_config_sha
from farkle.orchestration.profile_metadata import resolved_profile_metadata
from farkle.protocols import RUN_CONTEXT_CONTRACT_VERSION, implementation_contract
from farkle.utils.authenticated_contract import CodeIdentity, canonical_json_bytes, identity_sha256
from farkle.utils.os_memory import memory_boundary_provenance
from farkle.utils.parallel import (
    normalize_n_jobs,
    resolve_resource_policy,
    resolve_stage_parallel_policy,
)
from farkle.utils.writer import atomic_path

SEED_PAIR_ANALYSIS_DIRNAME = "seed_pair_analysis"
RUN_CONTEXT_FILENAME = "run_context.json"


@dataclass(frozen=True)
class SeedRunContext:
    """Resolved paths and config for a single seed run."""

    seed: int
    config: AppConfig
    results_root: Path
    analysis_root: Path
    active_config_path: Path

    @property
    def run_context_path(self) -> Path:
        """Return the separate runtime/layout lineage artifact."""

        return self.results_root / RUN_CONTEXT_FILENAME

    @classmethod
    def from_config(cls, cfg: AppConfig) -> "SeedRunContext":
        """Build a seed-run context from a resolved application config.

        Args:
            cfg: Loaded application config for a single-seed run.

        Returns:
            Seed context with resolved results, analysis, and config artifact paths.
        """
        return cls(
            seed=int(cfg.sim.seed),
            config=cfg,
            results_root=cfg.results_root,
            analysis_root=cfg.analysis_dir,
            active_config_path=cfg.results_root / "active_config.yaml",
        )


@dataclass
class RunContextConfig(AppConfig):
    """Config wrapper with run-specific path overrides."""

    _source_root_configs: tuple[AppConfig, ...] = field(
        default=(), init=False, repr=False, compare=False
    )
    _analysis_root_override: Path | None = field(default=None, init=False, repr=False)
    _root_input_layout_override: StageLayout | Mapping[str, str] | None = field(
        default=None, init=False, repr=False
    )

    @classmethod
    def from_base(
        cls,
        base: AppConfig,
        *,
        analysis_root: Path | None = None,
        root_input_layout: StageLayout | Mapping[str, str] | None = None,
        stage_layout: StageLayout | None = None,
    ) -> "RunContextConfig":
        """Clone a base config with run-specific path overrides.

        Args:
            base: Source config to copy.
            analysis_root: Optional override for the analysis output directory.
            root_input_layout: Stage folders owned by each source root.
            stage_layout: Optional replacement stage layout for the cloned config.

        Returns:
            A config instance that preserves the base settings while applying overrides.
        """
        init_values = {
            item.name: getattr(base, item.name) for item in fields(AppConfig) if item.init
        }
        run_cfg = cls(**init_values)
        run_cfg.config_sha = base.config_sha
        run_cfg._stage_layout = base._stage_layout
        run_cfg._code_identity = base._code_identity
        run_cfg._run_lineage_sha256 = base._run_lineage_sha256
        run_cfg._game_profile_sha256 = base._game_profile_sha256
        run_cfg.set_resource_limiter_mode(base.resource_limiter_mode)
        run_cfg._analysis_root_override = analysis_root
        run_cfg._root_input_layout_override = root_input_layout
        if stage_layout is not None:
            run_cfg.set_stage_layout(cast(StageLayout, stage_layout))
        return run_cfg

    @property
    def analysis_dir(self) -> Path:
        """Return the analysis directory, honoring any run-specific override.

        Returns:
            Path where analysis artifacts for the active run should be written.
        """
        if self._analysis_root_override is not None:
            return self._analysis_root_override
        return super().analysis_dir

    def root_input_stage_folder(self, key: str) -> str | None:
        """Resolve the canonical folder name for a root-owned stage.

        Args:
            key: Root-stage key whose folder mapping should be resolved.

        Returns:
            Folder name for the stage key, or ``None`` when no mapping is available.
        """
        layout = self._root_input_layout_override
        if layout is None:
            return super().root_input_stage_folder(key)
        if isinstance(layout, Mapping):
            folder = layout.get(key)
            return str(folder) if folder is not None else None
        if isinstance(layout, StageLayout):
            return layout.folder_for(key)
        return None


@dataclass(frozen=True)
class RootPairRunContext:
    """Resolved paths and config for the one-time root-pair analysis run."""

    root_pair: tuple[int, int]
    root_contexts: tuple[SeedRunContext, SeedRunContext]
    pair_root: Path
    analysis_root: Path
    config: RunContextConfig

    @property
    def active_config_path(self) -> Path:
        return self.pair_root / "active_config.yaml"

    @property
    def run_context_path(self) -> Path:
        return self.pair_root / RUN_CONTEXT_FILENAME

    @classmethod
    def from_root_contexts(
        cls,
        root_contexts: tuple[SeedRunContext, SeedRunContext],
        *,
        pair_root: Path,
    ) -> "RootPairRunContext":
        """Build the pair context from exactly two completed root contexts."""

        root_pair = (root_contexts[0].seed, root_contexts[1].seed)
        if len(set(root_pair)) != 2:
            raise ValueError(f"root-pair context requires two distinct roots, found {root_pair}")
        first = root_contexts[0]
        input_layout = cast(StageLayout, first.config.stage_layout)
        combine_folder = input_layout.folder_for("combine")
        if combine_folder is None:
            raise KeyError("Root-stage layout must include 'combine' for pair inputs")
        input_layout_override: dict[str, str] = {
            placement.definition.key: placement.folder_name for placement in input_layout.placements
        }
        pair_analysis_root = pair_root / SEED_PAIR_ANALYSIS_DIRNAME
        pair_sim = replace(
            first.config.sim,
            seed=root_pair[0],
            seed_list=list(root_pair),
        )
        pair_base = replace(first.config, sim=pair_sim)
        second = root_contexts[1].config
        if first.config._code_identity != second._code_identity:
            raise ValueError("Pair inputs have different producer Git identities")
        if first.config._game_profile_sha256 != second._game_profile_sha256:
            raise ValueError("Pair inputs have different scientific game profiles")
        from farkle.simulation.strategies import StrategyGridOptions

        def grid(cfg: AppConfig) -> StrategyGridOptions:
            return StrategyGridOptions.from_inputs(
                **{f.name: getattr(cfg.sim, f.name) for f in fields(StrategyGridOptions)}
            )

        if grid(first.config) != grid(second):
            raise ValueError("Pair inputs have different strategy grids")
        pair_base._code_identity = first.config._code_identity
        pair_base._game_profile_sha256 = first.config._game_profile_sha256
        pair_base.set_resource_limiter_mode(first.config.resource_limiter_mode)
        assign_config_sha(pair_base)
        run_cfg = RunContextConfig.from_base(
            pair_base,
            analysis_root=pair_analysis_root,
            root_input_layout=input_layout_override,
            stage_layout=resolve_root_pair_stage_layout(pair_base),
        )
        run_cfg._source_root_configs = tuple(context.config for context in root_contexts)
        return cls(
            root_pair=root_pair,
            root_contexts=root_contexts,
            pair_root=pair_root,
            analysis_root=pair_analysis_root,
            config=run_cfg,
        )


def _code_payload(code_identity: CodeIdentity) -> dict[str, object]:
    return {
        "commit": code_identity.commit,
        "policy": code_identity.policy,
        "state": code_identity.state,
        "dirty_fingerprint_sha256": code_identity.dirty_fingerprint_sha256,
    }


def resume_namespace(cfg: AppConfig, root: Path) -> str:
    return identity_sha256(
        {
            "roots": cfg.sim.seed_list or [cfg.sim.seed],
            "root": str(root.resolve()),
            "analysis": str(cfg.analysis_dir.resolve()),
            "layout": cfg.stage_layout.to_resolved_layout(),
            "source_roots": [
                (
                    str(parent.results_root.resolve()),
                    str(parent.analysis_dir.resolve()),
                    parent.stage_layout.to_resolved_layout(),
                )
                for parent in getattr(cfg, "_source_root_configs", ())
            ],
            "game_profile": cfg._game_profile_sha256,
        }
    )


def configure_run_lineage(
    context: SeedRunContext | RootPairRunContext,
    *,
    code_identity: CodeIdentity,
    parent_lifecycle_roots: tuple[str, ...] = (),
    game_profile_sha256: str | None = None,
) -> str:
    """Attach and return the immutable lineage identity used by stage freshness.

    Mutable execution controls and resolved physical paths are recorded in the
    run-context artifact but deliberately excluded from this identity.
    """

    cfg = context.config
    resolved_game_profile_sha256 = game_profile_sha256 or cfg._game_profile_sha256
    if resolved_game_profile_sha256 is not None and (
        len(resolved_game_profile_sha256) != 64
        or any(character not in "0123456789abcdef" for character in resolved_game_profile_sha256)
    ):
        raise ValueError("game_profile_sha256 must be a lowercase SHA-256 digest")
    public_config_sha = compute_config_sha(cfg)
    cfg.config_sha = public_config_sha
    roots = (
        list(context.root_pair) if isinstance(context, RootPairRunContext) else [int(context.seed)]
    )
    lineage_sha = run_lineage_digest(
        roots,
        parent_lifecycle_roots,
        cfg.stage_layout.to_resolved_layout(),
        code_identity,
        resolved_game_profile_sha256,
    )
    cfg._code_identity = code_identity
    cfg._run_lineage_sha256 = lineage_sha
    cfg._game_profile_sha256 = resolved_game_profile_sha256
    return lineage_sha


def run_lineage_digest(
    roots: list[int],
    parent_lifecycle_roots: tuple[str, ...],
    resolved_layout: list[dict[str, str | int]],
    code_identity: CodeIdentity,
    game_profile_sha256: str | None,
) -> str:
    """Reconstruct the immutable root or pair lineage carried by a producer."""
    lineage = {
        "run_context_contract_version": 2,
        "context_kind": "root_pair" if len(roots) == 2 else "root",
        "roots": roots,
        "parent_lifecycle_roots": list(parent_lifecycle_roots),
        "stage_layout_identity_sha256": identity_sha256(resolved_layout),
        "code_identity": _code_payload(code_identity),
    }
    if game_profile_sha256 is not None:
        lineage["game_profile_sha256"] = game_profile_sha256
    return identity_sha256(lineage)


def write_run_context_atomic(
    context: SeedRunContext | RootPairRunContext,
    *,
    code_identity: CodeIdentity,
    parent_lifecycle_roots: tuple[str, ...] = (),
    cli_overrides: tuple[str, ...] = (),
    worker_counts: Mapping[str, Mapping[str, object]] | None = None,
    game_profile_sha256: str | None = None,
    destination: Path | None = None,
) -> str:
    """Publish the authenticated runtime/layout artifact separately from YAML."""

    lineage_sha = configure_run_lineage(
        context,
        code_identity=code_identity,
        parent_lifecycle_roots=parent_lifecycle_roots,
        game_profile_sha256=game_profile_sha256,
    )
    cfg = context.config
    resolved_paths = {
        "results_root": str(
            context.pair_root if isinstance(context, RootPairRunContext) else context.results_root
        ),
        "analysis_root": str(context.analysis_root),
        "active_config": str(context.active_config_path),
        "temp_dir": str(cfg.io.temp_dir.resolve()) if cfg.io.temp_dir is not None else None,
    }
    worker_counts_payload = (
        {
            str(stage): {str(key): value for key, value in counts.items()}
            for stage, counts in worker_counts.items()
        }
        if worker_counts is not None
        else None
    )

    # Exact no-force resume must not churn authenticated provenance merely
    # because host-available memory telemetry changed between invocations.
    # Reuse is allowed only when every caller-controlled identity and execution
    # input is unchanged; explicit execution-policy changes still republish.
    if context.run_context_path.is_file() and worker_counts_payload is not None:
        existing = load_run_context(
            context.run_context_path,
            active_config_path=(
                context.active_config_path if context.active_config_path.is_file() else None
            ),
        )
        existing_execution = existing.get("execution_controls")
        stable_execution = {
            "sim_n_jobs": cfg.sim.n_jobs,
            "sim_mp_start_method": cfg.sim.mp_start_method,
            "sim_chunk_seconds": cfg.sim.desired_sec_per_chunk,
            "sim_checkpoint_seconds": cfg.sim.ckpt_every_sec,
            "ingest_n_jobs": cfg.ingest.n_jobs,
            "analysis_n_jobs": cfg.analysis.n_jobs,
            "analysis_mp_start_method": cfg.analysis.mp_start_method,
            "head2head_n_jobs": cfg.head2head.n_jobs,
            "parallel_seeds": False,
            "resources": asdict(cfg.resources),
            "resource_limiter_mode": cfg.resource_limiter_mode.value,
            "worker_counts": worker_counts_payload,
        }
        existing_stable_execution = (
            {key: existing_execution.get(key) for key in stable_execution}
            if isinstance(existing_execution, Mapping)
            else None
        )
        expected_extension = (
            {"game_profile_sha256": cfg._game_profile_sha256}
            if cfg._game_profile_sha256 is not None
            else None
        )
        if (
            existing.get("run_lineage_sha256") == lineage_sha
            and existing.get("public_config_sha256") == cfg.config_sha
            and existing.get("resource_config_sha256") == identity_sha256(asdict(cfg.resources))
            and existing.get("profile_config_sha256") == identity_sha256(asdict(cfg.profile))
            and existing.get("parent_lifecycle_roots") == list(parent_lifecycle_roots)
            and existing.get("resolved_paths") == resolved_paths
            and existing.get("resolved_stage_layout") == cfg.stage_layout.to_resolved_layout()
            and existing.get("code_identity") == _code_payload(code_identity)
            and existing.get("cli_overrides") == list(cli_overrides)
            and existing.get("lineage_extensions") == expected_extension
            and existing_stable_execution == stable_execution
        ):
            if destination is not None:
                with atomic_path(str(destination), temp_dir=cfg.io.temp_dir) as temporary:
                    Path(temporary).write_bytes(context.run_context_path.read_bytes())
            return lineage_sha

    def default_worker_metadata(stage: str, section: Any) -> dict[str, object]:
        requested = getattr(section, "n_jobs", None)
        resolved = normalize_n_jobs(requested, default=1)
        policy = resolve_stage_parallel_policy(
            stage,
            section,
            resources=cfg.resources,
        )
        return {
            "requested_n_jobs": requested,
            "resolved_n_jobs": resolved,
            "effective_n_jobs": policy.process_workers,
            "cpu_worker_cap": policy.cpu_worker_cap,
            "memory_worker_cap": policy.memory_worker_cap,
            "native_threads_per_worker": policy.native_threads_per_process,
            "estimated_worker_memory_mb": policy.estimated_worker_memory_mb,
            "scheduler_memory_budget_mb": policy.scheduler_memory_budget_mb,
            "parent_process_memory_mb": policy.parent_process_memory_mb,
            "resource_limiter_mode": policy.limiter_mode.value,
            "native_thread_limit_enabled": policy.limit_native_threads,
            "memory_limiters_enabled": policy.memory_limiters_enabled,
        }

    boundary = memory_boundary_provenance(cfg.resources)
    resolved_resources = resolve_resource_policy(cfg.resources)
    execution = {
        "sim_n_jobs": cfg.sim.n_jobs,
        "sim_mp_start_method": cfg.sim.mp_start_method,
        "sim_chunk_seconds": cfg.sim.desired_sec_per_chunk,
        "sim_checkpoint_seconds": cfg.sim.ckpt_every_sec,
        "ingest_n_jobs": cfg.ingest.n_jobs,
        "analysis_n_jobs": cfg.analysis.n_jobs,
        "analysis_mp_start_method": cfg.analysis.mp_start_method,
        "head2head_n_jobs": cfg.head2head.n_jobs,
        "parallel_seeds": False,
        "resources": asdict(cfg.resources),
        "resource_limiter_mode": cfg.resource_limiter_mode.value,
        "resource_policy": resolved_resources.as_metadata(
            effective_hard_limit_mb=cast(int | None, boundary.get("effective_hard_limit_mb"))
        ),
        "os_memory_boundary": boundary,
        "worker_counts": (
            worker_counts_payload
            if worker_counts_payload is not None
            else {
                "simulation": default_worker_metadata("simulation", cfg.sim),
                "ingest": default_worker_metadata("ingest", cfg.ingest),
                "analysis": default_worker_metadata("analysis", cfg.analysis),
                "head2head": default_worker_metadata("head2head", cfg.head2head),
            }
        ),
    }
    payload = {
        "run_context_contract_version": RUN_CONTEXT_CONTRACT_VERSION,
        "reuse_namespace_v1": resume_namespace(cfg, context.run_context_path.parent),
        "implementation_contract": implementation_contract(),
        "run_lineage_sha256": lineage_sha,
        "public_config_sha256": cfg.config_sha,
        "resource_config_sha256": identity_sha256(asdict(cfg.resources)),
        "profile_config_sha256": identity_sha256(asdict(cfg.profile)),
        "profile": resolved_profile_metadata(cfg),
        "parent_lifecycle_roots": list(parent_lifecycle_roots),
        "resolved_paths": resolved_paths,
        "resolved_stage_layout": cfg.stage_layout.to_resolved_layout(),
        "execution_controls": execution,
        "code_identity": _code_payload(code_identity),
        "cli_overrides": list(cli_overrides),
    }
    if cfg._game_profile_sha256 is not None:
        payload["lineage_extensions"] = {
            "game_profile_sha256": cfg._game_profile_sha256,
        }
    payload["run_context_sha256"] = identity_sha256(payload)
    path = destination or context.run_context_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(str(path), temp_dir=cfg.io.temp_dir) as temporary:
        Path(temporary).write_bytes(canonical_json_bytes(payload) + b"\n")
    return lineage_sha


def load_run_context(
    path: Path,
    *,
    active_config_path: Path | None = None,
    parsed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load and authenticate a persisted runtime/layout context."""
    from farkle.utils.evidence_reader import read_evidence_bytes

    payload = (
        json.loads(read_evidence_bytes(path).decode("utf-8")) if parsed is None else dict(parsed)
    )
    if not isinstance(payload, dict):
        raise ValueError("run context must contain a JSON object")
    recorded = payload.pop("run_context_sha256", None)
    if recorded != identity_sha256(payload):
        raise ValueError("run context hash does not match its canonical payload")
    payload["run_context_sha256"] = recorded
    if (
        payload.get("run_context_contract_version") == RUN_CONTEXT_CONTRACT_VERSION
        and payload.get("implementation_contract") != implementation_contract()
    ):
        raise ValueError("run context does not bind the current implementation contract")
    if active_config_path is not None:
        from farkle.config import load_app_config

        if payload.get("run_context_contract_version") != RUN_CONTEXT_CONTRACT_VERSION:
            raise ValueError(
                "retired run-context schema cannot authenticate a current configuration"
            )
        roots = payload.get("parent_lifecycle_roots")
        expected_roots = 2 if isinstance(roots, list) and len(roots) == 2 else None
        config = load_app_config(active_config_path, seed_list_len=expected_roots)
        if compute_config_sha(config) != payload.get("public_config_sha256"):
            raise ValueError("run context does not bind the adjacent public configuration")
        if identity_sha256(asdict(config.resources)) != payload.get("resource_config_sha256"):
            raise ValueError("run context does not bind adjacent execution resource controls")
        if identity_sha256(asdict(config.profile)) != payload.get("profile_config_sha256"):
            raise ValueError("run context does not bind the adjacent run profile")
        resolved_paths = payload.get("resolved_paths")
        expected_temp_dir = (
            str(config.io.temp_dir.resolve()) if config.io.temp_dir is not None else None
        )
        if (
            not isinstance(resolved_paths, Mapping)
            or resolved_paths.get("temp_dir") != expected_temp_dir
        ):
            raise ValueError("run context does not bind the adjacent scratch path")
    return payload


__all__ = [
    "RUN_CONTEXT_FILENAME",
    "SEED_PAIR_ANALYSIS_DIRNAME",
    "RootPairRunContext",
    "RunContextConfig",
    "SeedRunContext",
    "configure_run_lineage",
    "load_run_context",
    "write_run_context_atomic",
]
