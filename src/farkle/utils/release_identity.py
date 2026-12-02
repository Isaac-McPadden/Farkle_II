"""Release-path adapters for authenticated artifact contract version 3.

The analysis code historically assembled rich semantic metadata before calling
the shared atomic writers.  This module translates that already-implemented
behavior into the typed v3 identities at the publication boundary.  Contract-2
sidecars are never upgraded or accepted as v3 sources.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

import numpy as np

from farkle.config import AppConfig, ArtifactScope
from farkle.protocols import (
    ARTIFACT_CONTRACT_VERSION,
    CANDIDATE_FAMILY_VERSION,
    CONDITIONING_VERSION,
    DERIVED_SCHEMA_VERSION,
    ESTIMAND_VERSION,
    RNG_SCHEME_VERSION,
)
from farkle.utils.artifact_contract import (
    ArtifactContractError,
    ArtifactSidecar,
    make_staged_path,
    read_json_file_with_retry,
    sha256_file,
    sidecar_path,
)
from farkle.utils.authenticated_contract import (
    LIFECYCLE_CONTRACT_VERSION,
    ArtifactFormatIdentity,
    ArtifactMismatchError,
    AuthenticatedCompletion,
    AuthenticatedSidecar,
    CanonicalArtifactLocation,
    CodeIdentity,
    CodeIdentityPolicy,
    CompletionOutputIdentity,
    ImmutableManifestSidecar,
    ManifestEntry,
    ManifestRootIdentity,
    MethodContract,
    SourceArtifactIdentity,
    StageIdentity,
    VersionIdentity,
    _classify_loaded_completion,
    _CompletionVerification,
    _read_authenticated_sidecar_with_sha256,
    canonical_json_bytes,
    capture_source_artifact_unbound,
    classify_authenticated_lifecycle,
    derive_canonical_location,
    identity_sha256,
    load_authenticated_completion,
    load_authenticated_sidecar,
    load_immutable_manifest_sidecar,
    make_stage_identity,
    producer_code_identity,
    publish_immutable_manifest_bytes_atomic,
    publish_staged_authenticated_artifact_atomic,
    recover_interrupted_publication,
    resolve_code_identity,
    restore_verified_publication,
    validate_authenticated_artifact_metadata,
    validate_authenticated_artifact_unbound,
    write_authenticated_completion_atomic,
)
from farkle.utils.schema_helpers import OUTCOME_SCHEMA_VERSION, TOURNAMENT_METHOD_VERSION
from farkle.utils.scientific_identity import producer_config_identity
from farkle.utils.scientific_runtime import numerical_observation
from farkle.utils.stage_completion import CompletionState

_GLOBAL_VERSION_KEYS = {
    "artifact_contract_version",
    "rng_scheme_version",
    "outcome_schema_version",
    "schema_version",
    "estimand_version",
    "conditioning_version",
}
_CONTROL_SUFFIXES = (".done.json", ".yaml", ".yml")


@dataclass(frozen=True, slots=True)
class CapturedV3Inputs:
    """Pickle-safe upstream identities resolved once by the parent process."""

    sources: tuple[SourceArtifactIdentity, ...]
    manifests: tuple[ManifestRootIdentity, ...]
    source_paths: tuple[tuple[str, str], ...]
    manifest_paths: tuple[tuple[str, str, str], ...]
    controls: tuple[tuple[str, str, str], ...]

    @property
    def designs(self) -> dict[str, str]:
        return {role: digest for role, _path, digest in self.controls}


def is_v3_config(cfg: AppConfig | None) -> bool:
    """Return whether a current application config owns this publication."""

    return cfg is not None


def _stage_key_for_path(cfg: AppConfig, path: Path, producer: str) -> str:
    resolved = path.resolve()
    if resolved == cfg.results_root.resolve() or cfg.results_root.resolve() in resolved.parents:
        analysis_root = cfg.analysis_dir.resolve()
        if resolved != analysis_root and analysis_root not in resolved.parents:
            return "simulation"
    matches: list[tuple[int, str]] = []
    for placement in cfg.stage_layout.placements:
        root = (cfg.analysis_dir / placement.folder_name).resolve()
        if resolved == root or root in resolved.parents:
            matches.append((len(root.parts), placement.definition.key))
    if matches:
        return max(matches)[1]
    normalized = producer.lower()
    aliases = {
        "trueskill_screening": "trueskill",
        "hgb": "hgb",
        "metrics": "metrics",
        "candidate_family": "candidate_freeze",
    }
    stage_key = aliases.get(normalized, normalized)
    try:
        cfg.stage_dir(stage_key, create=False)
    except KeyError as exc:
        raise ArtifactContractError(f"cannot derive canonical v3 stage for {path}") from exc
    return stage_key


def _method_versions(
    cfg: AppConfig,
    *,
    stage_key: str,
    metadata: ArtifactSidecar,
) -> tuple[dict[str, int], int]:
    versions: dict[str, int] = {}
    for key, value in cfg.freshness_key().items():
        if (
            key.endswith("_version")
            and key not in _GLOBAL_VERSION_KEYS
            and isinstance(value, int)
            and not isinstance(value, bool)
        ):
            versions[key] = int(value)
    parameters = metadata.method_contract.get("parameters") or {}
    for key, value in parameters.items():
        if stage_key == "rng_diagnostics" and key == "method_version":
            # The parent owns preflight/monitor v1 and exhaustive-lag v4.
            # Operation versions remain in each typed MethodContract; the
            # shared version vector uses their separately named identities.
            continue
        if (
            key.endswith("_version")
            and key not in _GLOBAL_VERSION_KEYS
            and isinstance(value, int)
            and not isinstance(value, bool)
        ):
            versions[key] = int(value)
    hgb_versions: dict[str, int] = {}
    ingest_versions: dict[str, int] = {"tournament_method_version": TOURNAMENT_METHOD_VERSION}
    if stage_key == "ingest":
        from farkle.analysis.ingest import INGEST_PHYSICAL_LAYOUT_VERSION

        ingest_versions["ingest_physical_layout_version"] = INGEST_PHYSICAL_LAYOUT_VERSION
    from farkle.analysis.outcome_distributions import OUTCOME_METHOD_VERSION

    if stage_key == "hgb":
        # Import lazily to avoid making the authenticated-contract primitives
        # depend on analysis modules during module initialization.  HGB owns
        # these current method identities; completion classification must use
        # the same values as the stage wrapper so a method bump is stale.
        from farkle.analysis import hgb_feat

        hgb_versions = {
            "hgb_method_version": hgb_feat.HGB_METHOD_VERSION,
            "hgb_rng_method_version": hgb_feat.HGB_RNG_METHOD_VERSION,
            "hgb_fold_construction_version": hgb_feat.HGB_FOLD_CONSTRUCTION_VERSION,
            "parameter_response_method_version": 1,
        }
    metrics_versions: dict[str, int] = {}
    if stage_key == "metrics":
        from farkle.analysis.all_player_metrics import ALL_PLAYER_BATCH_METHOD_VERSION
        from farkle.analysis.seat_behavior import METHOD_VERSION as SEAT_BEHAVIOR_METHOD_VERSION

        metrics_versions = {
            "all_player_batch_method_version": ALL_PLAYER_BATCH_METHOD_VERSION,
            "seat_behavior_method_version": SEAT_BEHAVIOR_METHOD_VERSION,
        }
    reporting_versions: dict[str, int] = {}
    if stage_key == "reporting":
        from farkle.analysis.behavior_reporting import BEHAVIOR_REPORT_METHOD_VERSION

        reporting_versions = {"behavior_report_method_version": BEHAVIOR_REPORT_METHOD_VERSION}
    stage_versions = {
        "simulation": {"tournament_method_version": TOURNAMENT_METHOD_VERSION},
        "ingest": ingest_versions,
        "metrics": {
            "outcome_distribution_method_version": OUTCOME_METHOD_VERSION,
            "outcome_precision_method_version": 1,
            **metrics_versions,
            "turn_opportunity_method_version": 1,
        },
        "rng_diagnostics": {
            "rng_diagnostic_method_version": 4,
            "rng_monitor_method_version": 1,
            "rng_preflight_method_version": 1,
        },
        "trueskill": {
            "trueskill_method_version": 3,
            "trueskill_diagnostic_method_version": 2,
        },
        "hgb": hgb_versions,
        "root_stability": {"root_stability_method_version": 3},
        "candidate_freeze": {"candidate_family_version": CANDIDATE_FAMILY_VERSION},
        "h2h_power": {"h2h_method_version": 2, "h2h_power_method_version": 2},
        "h2h_execute": {"h2h_method_version": 2, "h2h_execution_method_version": 2},
        "h2h_inference": {
            "h2h_method_version": 2,
            "h2h_inference_method_version": 3,
        },
        "h2h_digest": {"h2h_method_version": 2, "dominance_method_version": 2},
        "agreement": {"structure_agreement_method_version": 2},
        "reporting": {
            "structure_report_contract_version": 11,
            "analysis_guide_method_version": 1,
            "migration_report_version": 3,
            "reporting_method_version": 2,
            **reporting_versions,
        },
    }
    versions.update(stage_versions.get(stage_key, {}))
    explicit = parameters.get("method_version")
    if isinstance(explicit, int) and not isinstance(explicit, bool):
        method_version = explicit
    else:
        candidates = [
            value
            for key, value in versions.items()
            if key.startswith(stage_key) and key.endswith("_method_version")
        ]
        method_version = candidates[0] if candidates else 1
    if stage_key != "rng_diagnostics":
        versions.setdefault(f"{stage_key}_operation_method_version", method_version)
    return dict(sorted(versions.items())), method_version


def _versions(
    cfg: AppConfig,
    *,
    stage_key: str,
    metadata: ArtifactSidecar,
) -> tuple[VersionIdentity, int]:
    method_versions, method_version = _method_versions(
        cfg,
        stage_key=stage_key,
        metadata=metadata,
    )
    return (
        VersionIdentity(
            artifact_contract_version=ARTIFACT_CONTRACT_VERSION,
            lifecycle_contract_version=LIFECYCLE_CONTRACT_VERSION,
            rng_scheme_version=RNG_SCHEME_VERSION,
            outcome_schema_version=OUTCOME_SCHEMA_VERSION,
            schema_version=DERIVED_SCHEMA_VERSION,
            estimand_version=ESTIMAND_VERSION,
            conditioning_version=CONDITIONING_VERSION,
            method_versions=method_versions,
        ),
        method_version,
    )


def _typed_method(
    cfg: AppConfig,
    metadata: ArtifactSidecar,
    *,
    method_version: int,
) -> MethodContract:
    parameters = metadata.method_contract.get("parameters") or {}

    def _optional_int(name: str) -> int | None:
        value = parameters.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return int(value)
        return None

    raw_lags = parameters.get("normalized_lags")
    rng_lags = (
        tuple(int(value) for value in raw_lags)
        if isinstance(raw_lags, (list, tuple))
        and all(isinstance(value, int) and not isinstance(value, bool) for value in raw_lags)
        else ()
    )

    def _hash(name: str) -> str | None:
        value = parameters.get(name)
        return value if isinstance(value, str) and len(value) == 64 else None

    weights = (
        None
        if metadata.k_weights is None
        else tuple((int(key), float(value)) for key, value in sorted(metadata.k_weights.items()))
    )
    roots = tuple(sorted({int(value) for value in cfg.sim.seed_list or [cfg.sim.seed]}))
    return MethodContract(
        procedure=metadata.operation,
        method_version=method_version,
        baseline=metadata.baseline,
        replication_unit=metadata.replication_unit,
        k_weights=weights,
        multiplicity=str(parameters.get("multiplicity", cfg.freshness_key()["multiplicity"])),
        family_hash=_hash("family_hash"),
        schedule_hash=_hash("schedule_hash"),
        practical_margin=(
            float(parameters["practical_margin"])
            if isinstance(parameters.get("practical_margin"), (int, float))
            else None
        ),
        equivalence_margin=(
            float(parameters["equivalence_margin"])
            if isinstance(parameters.get("equivalence_margin"), (int, float))
            else None
        ),
        ordinary_alpha=(
            float(parameters["ordinary_alpha"])
            if isinstance(parameters.get("ordinary_alpha"), (int, float))
            else None
        ),
        simultaneous_alpha=(
            float(parameters["simultaneous_alpha"])
            if isinstance(parameters.get("simultaneous_alpha"), (int, float))
            else None
        ),
        conditioning=metadata.conditioning,
        source_scope=metadata.source_scope,
        root_seeds=roots,
        player_counts=tuple(metadata.player_counts),
        required_player_counts=tuple(metadata.required_player_counts),
        weighted_quantity=metadata.weighted_quantity,
        support_count_role=metadata.support_count_role,
        uncertainty_method=metadata.uncertainty_method,
        k_aggregation_method=metadata.k_aggregation_method,
        missing_cell_policy=metadata.missing_cell_policy,
        seed_scope=metadata.seed_scope,
        consistency_columns=tuple(metadata.consistency_columns),
        grouping_keys=tuple(metadata.grouping_keys),
        semantic_contract_sha256=identity_sha256(metadata.method_contract),
        rng_effective_matchup_group_cap=_optional_int("effective_matchup_group_cap"),
        rng_diagnostic_lags=rng_lags,
        rng_tracked_matchup_group_count=_optional_int("tracked_matchup_group_count"),
        rng_skipped_matchup_group_count=_optional_int("skipped_matchup_group_count"),
        rng_skipped_matchup_row_count=_optional_int("skipped_matchup_row_count"),
    )


def _source_role(source: AuthenticatedSidecar) -> str:
    location = source.artifact.location
    root_bits = "_".join(str(value) for value in source.method_contract.root_seeds) or "none"
    k = "all" if location.player_count is None else str(location.player_count)
    relative = location.relative_path.replace("/", ".").replace("\\", ".")
    return f"artifact.{location.stage_key}.{location.scope}." f"k_{k}.roots_{root_bits}.{relative}"


def _manifest_role(source: Any) -> str:
    location = source.location
    k = "all" if location.player_count is None else str(location.player_count)
    relative = location.relative_path.replace("/", ".").replace("\\", ".")
    return f"manifest.{location.stage_key}.{location.scope}.k_{k}.{relative}"


def exact_direct_sources(output: Path, sources: Sequence[Path]) -> bool:
    """Check the caller's complete input inventory, including cross-root rating cells."""
    metadata = load_authenticated_sidecar(output)
    expected = {_source_role(load_authenticated_sidecar(path)): path for path in sources}
    if len(expected) != len(sources) or set(expected) != {
        source.logical_role for source in metadata.source_artifacts
    }:
        return False
    return all(
        sha256_file(sidecar_path(expected[source.logical_role])) == source.sidecar_sha256
        for source in metadata.source_artifacts
    )


def _capture_inputs(
    metadata: ArtifactSidecar,
    *,
    shared_proposals: Mapping[Path, tuple[AuthenticatedSidecar, str]] | None = None,
) -> tuple[
    tuple[SourceArtifactIdentity, ...],
    tuple[ManifestRootIdentity, ...],
    dict[str, Path],
    dict[str, tuple[Path, Path]],
    dict[str, str],
    dict[str, Path],
]:
    captured = metadata._captured_v3_inputs
    if captured is not None:
        if not isinstance(captured, CapturedV3Inputs):
            raise ArtifactContractError("invalid captured v3 input snapshot")
        if metadata._cfg is None:
            raise ArtifactContractError("captured v3 inputs require their owning config")
        captured_source_paths = {role: Path(path) for role, path in captured.source_paths}
        captured_manifest_paths = {
            role: (Path(path), Path(adjacent)) for role, path, adjacent in captured.manifest_paths
        }
        for source in captured.sources:
            path = captured_source_paths.get(source.logical_role)
            if path is None:
                raise ArtifactContractError("captured source path inventory is incomplete")
            loaded = validate_authenticated_artifact_metadata(
                path,
                cfg=metadata._cfg,
                expected_sidecar_sha256=source.sidecar_sha256,
            )
            if (
                loaded.artifact != source.artifact
                or loaded.sidecar_contract_sha256 != source.sidecar_contract_sha256
            ):
                raise ArtifactContractError(
                    f"captured source identity changed: {source.logical_role}"
                )
        for captured_manifest_identity in captured.manifests:
            paths = captured_manifest_paths.get(captured_manifest_identity.logical_role)
            if paths is None:
                raise ArtifactContractError("captured manifest path inventory is incomplete")
            path, adjacent = paths
            loaded_manifest = load_immutable_manifest_sidecar(path)
            if (
                loaded_manifest.location != captured_manifest_identity.location
                or loaded_manifest.manifest_sha256 != captured_manifest_identity.manifest_sha256
                or loaded_manifest.sidecar_contract_sha256
                != captured_manifest_identity.sidecar_contract_sha256
                or loaded_manifest.summary != captured_manifest_identity.summary
                or sha256_file(path) != captured_manifest_identity.manifest_sha256
                or sha256_file(adjacent) != captured_manifest_identity.sidecar_sha256
            ):
                raise ArtifactContractError(
                    "captured manifest identity changed: "
                    f"{captured_manifest_identity.logical_role}"
                )
        for role, raw_path, digest in captured.controls:
            path = Path(raw_path)
            if not path.is_file() or sha256_file(path) != digest:
                raise ArtifactContractError(f"captured control identity changed: {role}")
        return (
            captured.sources,
            captured.manifests,
            captured_source_paths,
            captured_manifest_paths,
            captured.designs,
            {role: Path(path) for role, path, _ in captured.controls},
        )

    sources: list[SourceArtifactIdentity] = []
    manifests: list[ManifestRootIdentity] = []
    source_paths: dict[str, Path] = {}
    manifest_paths: dict[str, tuple[Path, Path]] = {}
    designs: dict[str, str] = {}
    control_paths: dict[str, Path] = {}
    if metadata._cfg is None:
        raise ArtifactContractError("authenticated source capture requires its owning config")
    proposals = shared_proposals or {}
    for raw_path in metadata.source_artifacts:
        path = Path(raw_path)
        adjacent = sidecar_path(path)
        proposal = proposals.get(path)
        if proposal is not None:
            loaded, sidecar_digest = proposal
        elif adjacent.exists():
            payload = read_json_file_with_retry(adjacent)
            version = (
                payload.get("artifact_contract_version") if isinstance(payload, dict) else None
            )
            if version != 3:
                raise ArtifactContractError(
                    f"contract-v2 source cannot satisfy a v3 publication: {path}"
                )
            if "manifest_contract_version" in payload:
                manifest = load_immutable_manifest_sidecar(path)
                manifest_versions = manifest.stage_identity.versions
                if (
                    manifest_versions.artifact_contract_version,
                    manifest_versions.rng_scheme_version,
                    manifest_versions.outcome_schema_version,
                    manifest_versions.schema_version,
                    manifest_versions.estimand_version,
                    manifest_versions.conditioning_version,
                ) != (3, 2, 2, 2, 2, 2):
                    raise ArtifactContractError(
                        f"manifest has incompatible v3 version identity: {path}"
                    )
                role = _manifest_role(manifest)
                captured_manifest = ManifestRootIdentity(
                    logical_role=role,
                    location=manifest.location,
                    manifest_sha256=manifest.manifest_sha256,
                    sidecar_sha256=sha256_file(adjacent),
                    sidecar_contract_sha256=manifest.sidecar_contract_sha256,
                    summary=manifest.summary,
                )
                manifests.append(captured_manifest)
                manifest_paths[role] = (path, adjacent)
                continue
            loaded = validate_authenticated_artifact_unbound(path, validate_provenance=False)
            sidecar_digest = None
        elif path.name.endswith(_CONTROL_SUFFIXES):
            if not path.is_file():
                raise ArtifactContractError(f"required control identity is missing: {path}")
            role = f"control:{path.name}:{len(designs):04d}"
            designs[role] = sha256_file(path)
            control_paths[role] = path
            continue
        else:
            raise ArtifactContractError(
                f"v3 source artifact is missing an authenticated sidecar: {path}"
            )
        if (
            loaded.versions.artifact_contract_version,
            loaded.versions.rng_scheme_version,
            loaded.versions.outcome_schema_version,
            loaded.versions.schema_version,
            loaded.versions.estimand_version,
            loaded.versions.conditioning_version,
        ) != (3, 2, 2, 2, 2, 2):
            raise ArtifactContractError(f"source has incompatible v3 version identity: {path}")
        role = _source_role(loaded)
        if sidecar_digest is None:
            captured_source = capture_source_artifact_unbound(path, logical_role=role)
        else:
            captured_source = SourceArtifactIdentity(
                logical_role=role,
                artifact=loaded.artifact,
                sidecar_sha256=sidecar_digest,
                sidecar_contract_sha256=loaded.sidecar_contract_sha256,
            )
        sources.append(captured_source)
        source_paths[role] = path
    sources.sort(key=lambda item: item.logical_role)
    manifests.sort(key=lambda item: item.logical_role)
    source_paths = {item.logical_role: source_paths[item.logical_role] for item in sources}
    manifest_paths = {item.logical_role: manifest_paths[item.logical_role] for item in manifests}
    return (
        tuple(sources),
        tuple(manifests),
        source_paths,
        manifest_paths,
        designs,
        control_paths,
    )


def capture_v3_inputs(metadata: ArtifactSidecar) -> CapturedV3Inputs:
    """Resolve and authenticate a metadata template's inputs exactly once."""

    if metadata._captured_v3_inputs is not None:
        captured = metadata._captured_v3_inputs
        if not isinstance(captured, CapturedV3Inputs):
            raise ArtifactContractError("invalid captured v3 input snapshot")
        return captured
    sources, manifests, source_paths, manifest_paths, designs, controls = _capture_inputs(metadata)
    return CapturedV3Inputs(
        sources=sources,
        manifests=manifests,
        source_paths=tuple((role, str(path)) for role, path in source_paths.items()),
        manifest_paths=tuple(
            (role, str(paths[0]), str(paths[1])) for role, paths in manifest_paths.items()
        ),
        controls=tuple((role, str(path), designs[role]) for role, path in controls.items()),
    )


def recover_simulation_output(
    cfg: AppConfig, path: Path, template: ArtifactSidecar, *, check_path: Callable[[Path], object]
) -> None:
    """Bind recovery to the same cell, method and exact inputs as publication."""
    from farkle.utils.scientific_reuse import compatible_producer

    location = derive_canonical_location(cfg, path, stage_key="simulation")
    versions, version = _versions(cfg, stage_key="simulation", metadata=template)
    method = _typed_method(cfg, template, method_version=version)
    inputs = [Path(p) for p in template.source_artifacts]

    def check_owner(metadata: AuthenticatedSidecar) -> None:
        stage = metadata.stage_identity
        if (
            metadata.artifact.location != location
            or metadata.artifact.logical_operation != method.procedure
            or metadata.artifact.format_identity != _format_identity(path, path)
            or metadata.method_contract.sha256 != method.sha256
            or metadata.versions != versions
            or stage.stage_key != "simulation"
            or stage.stage_cache_key_version != cfg.stage_cache_key_version("simulation")
            or stage.stage_config.sha256 != producer_config_identity(cfg, "simulation").sha256
            or stage.immutable_design_identities.get("stage_dependencies_v1")
            != cfg.stage_config_sha("simulation")
            or stage.immutable_design_identities.get("game_profile_sha256")
            != cfg._game_profile_sha256
            or not compatible_producer(stage, producer_code_identity(cfg))
            or metadata.manifest_roots
            or metadata.source_artifacts != capture_v3_inputs(template).sources
        ):
            raise ArtifactMismatchError(f"Incompatible simulation publication backup for {path}")

    restore_verified_publication(
        path, check_path=check_path, check_owner=check_owner, sources=inputs
    )


def scientific_artifact_binding(source: AuthenticatedSidecar, code: CodeIdentity) -> str:
    origin = source.stage_identity.immutable_design_identities.get("publication_science_v1")
    from farkle.utils.scientific_reuse import compatible_producer

    if origin is None or not compatible_producer(source.stage_identity, code):
        raise ArtifactContractError(
            f"Unclassified or incompatible upstream producer science at {source.artifact.location}"
        )
    return identity_sha256({"artifact": source.artifact, "producer": origin})


def _scientific_source_bindings(
    code: CodeIdentity,
    sources: Sequence[SourceArtifactIdentity],
    manifests: Sequence[ManifestRootIdentity],
    source_paths: Mapping[str, Path],
    manifest_paths: Mapping[str, tuple[Path, Path]],
    shared_proposals: Mapping[Path, tuple[AuthenticatedSidecar, str]],
) -> tuple[dict[str, str], list[StageIdentity]]:
    """Propagate producer science separately from the exact v3 provenance edges."""
    from farkle.utils.scientific_reuse import compatible_producer

    bindings: dict[str, str] = {}
    upstream_stages: list[StageIdentity] = []
    for source in sources:
        path = source_paths[source.logical_role]
        proposal = shared_proposals.get(path)
        metadata = load_authenticated_sidecar(path) if proposal is None else proposal[0]
        if metadata.sidecar_contract_sha256 != source.sidecar_contract_sha256:
            raise ArtifactContractError(
                f"scientific input changed during capture: {source.logical_role}"
            )
        upstream_stages.append(metadata.stage_identity)
        bindings[source.logical_role] = scientific_artifact_binding(metadata, code)
    for manifest in manifests:
        path, _ = manifest_paths[manifest.logical_role]
        upstream = load_immutable_manifest_sidecar(path)
        origin = upstream.stage_identity.immutable_design_identities.get("publication_science_v1")
        if (
            origin is None
            or upstream.sidecar_contract_sha256 != manifest.sidecar_contract_sha256
            or not compatible_producer(upstream.stage_identity, code)
        ):
            raise ArtifactContractError(
                f"Missing or incompatible scientific manifest identity at {path}"
            )
        members = upstream.stage_identity.immutable_design_identities.get("manifest_members_v1")
        if members is None:
            raise ArtifactContractError(f"Unclassified scientific manifest members at {path}")
        upstream_stages.append(upstream.stage_identity)
        bindings[manifest.logical_role] = identity_sha256(
            {"producer": origin, "location": manifest.location, "members": members}
        )
    return bindings, upstream_stages


def local_publication_leaf(
    cfg: AppConfig, stage: str, method: MethodContract, path: Path
) -> Literal["exact_roll", "migration_inventory"] | None:
    """Classify canonical publications with no upstream scientific artifacts."""
    if (
        stage == "game_stats"
        and method.procedure == "exact_enumeration"
        and path.resolve()
        in (cfg.exact_roll_distribution_path().resolve(), cfg.exact_roll_summary_path().resolve())
    ):
        return "exact_roll"
    if (
        stage == "reporting"
        and method.procedure == "inventory_ignored_on_disk_artifacts"
        and path.resolve() == cfg.migration_report_path().resolve()
    ):
        return "migration_inventory"
    return None


def _bind_publication_science(
    cfg: AppConfig,
    stage: str,
    designs: dict[str, str],
    method: MethodContract,
    versions: VersionIdentity,
    code: CodeIdentity,
    sources: Sequence[SourceArtifactIdentity],
    manifests: Sequence[ManifestRootIdentity],
    source_paths: Mapping[str, Path],
    manifest_paths: Mapping[str, tuple[Path, Path]],
    *,
    path: Path | None = None,
    shared_proposals: Mapping[Path, tuple[AuthenticatedSidecar, str]] | None = None,
) -> None:
    from farkle.utils.scientific_reuse import common_strategy_roster, publication_closure

    components = cfg.stage_config_sha(stage)
    bindings, upstream = _scientific_source_bindings(
        code, sources, manifests, source_paths, manifest_paths, shared_proposals or {}
    )
    roster = common_strategy_roster(upstream)
    if roster is not None:
        designs["ordered_builtin_roster_v1"] = roster
    designs.update(
        publication_closure(
            cfg,
            stage,
            components,
            upstream,
            classified_leaf=(
                stage == "simulation"
                and method.procedure == "publish_strategy_manifest"
                and "ordered_builtin_roster_v1" in designs
            )
            or (stage == "rng_diagnostics" and "preflight_design_v2" in designs)
            or (path is not None and local_publication_leaf(cfg, stage, method, path) is not None),
        )
    )
    designs["stage_dependencies_v1"] = components
    designs["publication_science_v1"] = publication_science_digest(
        stage,
        components,
        method,
        versions,
        designs,
        bindings,
        has_sources=bool(sources),
        has_manifests=bool(manifests),
    )


def publication_science_controls(
    stage: str,
    method: MethodContract,
    designs: Mapping[str, str],
    *,
    has_sources: bool,
    has_manifests: bool,
) -> dict[str, str]:
    return {
        key: value
        for key, value in designs.items()
        if key.startswith("control:")
        and not (
            ".done.json:" in key
            and has_sources
            and (
                (stage == "metrics" and method.procedure.startswith("outcome_"))
                or (method.procedure == "ingest_simulation_rows" and has_manifests)
            )
        )
    }


def publication_science_digest(
    stage: str,
    components: str,
    method: MethodContract,
    versions: VersionIdentity,
    designs: Mapping[str, str],
    bindings: Mapping[str, str],
    *,
    has_sources: bool,
    has_manifests: bool,
) -> str:
    """Hash the typed scientific publication and its authenticated direct inputs."""
    return identity_sha256(
        {
            "version": 1,
            "stage_dependencies": components,
            "method": method,
            "versions": versions,
            "sources": bindings,
            "controls": publication_science_controls(
                stage,
                method,
                designs,
                has_sources=has_sources,
                has_manifests=has_manifests,
            ),
        }
    )


def _format_identity(path: Path, staged_path: Path) -> ArtifactFormatIdentity | None:
    if path.suffix.lower() == ".parquet":
        return None
    suffix = path.suffix.lower()
    media_type = {
        ".json": "application/json",
        ".jsonl": "application/x-ndjson",
        ".md": "text/markdown; charset=utf-8",
        ".txt": "text/plain; charset=utf-8",
        ".png": "image/png",
        ".npy": "application/x-npy",
        ".pkl": "application/x-python-pickle",
        ".yaml": "application/yaml",
        ".yml": "application/yaml",
    }.get(suffix, "application/octet-stream")
    structural: str | None = None
    if suffix == ".json":
        payload = json.loads(staged_path.read_text(encoding="utf-8"))
        structural = identity_sha256(_json_shape(payload))
    elif suffix == ".jsonl":
        text = staged_path.read_text(encoding="utf-8")
        try:
            shapes = {json.dumps(_json_shape(json.loads(text)), sort_keys=True)}
        except json.JSONDecodeError:
            shapes = {
                json.dumps(_json_shape(json.loads(line)), sort_keys=True)
                for line in text.splitlines()
                if line.strip()
            }
        structural = identity_sha256(sorted(shapes))
    elif suffix in {".md", ".txt", ".yaml", ".yml"}:
        staged_path.read_text(encoding="utf-8")
    elif suffix == ".png":
        if not staged_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
            raise ArtifactContractError(f"invalid PNG artifact: {path}")
    elif suffix == ".npy":
        try:
            array = np.load(staged_path, mmap_mode="r", allow_pickle=False)
            structural = identity_sha256({"dtype": array.dtype.descr, "shape": list(array.shape)})
            del array
        except (OSError, TypeError, ValueError) as exc:
            raise ArtifactContractError(f"invalid NumPy artifact: {path}") from exc
    return ArtifactFormatIdentity(
        media_type=media_type,
        format_version=1,
        structural_schema_sha256=structural,
    )


def _json_shape(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_shape(item) for key, item in sorted(value.items())}
    if isinstance(value, list):
        return [_json_shape(value[0])] if value else []
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    raise ArtifactContractError(f"unsupported JSON value {type(value).__name__}")


def _shared_source_proposals(
    cfg: AppConfig, stage_key: str, metadata: ArtifactSidecar
) -> dict[Path, tuple[AuthenticatedSidecar, str]]:
    """Read proposed lineage for the repeatedly published simulation and H2H inputs.

    The atomic writer independently authenticates these edges under its input
    guards before installing either canonical file.
    """
    if metadata._captured_v3_inputs is not None or not metadata.source_artifacts:
        return {}
    if stage_key == "simulation":
        shared = {cfg.strategy_manifest_root_path().absolute()}
        shared.update(
            cfg.simulation_workload_plan_path(k).absolute() for k in metadata.player_counts
        )
    elif stage_key == "h2h_execute" and cfg.stage_layout.folder_for("h2h_power") is not None:
        shared = {cfg.h2h_block_manifest_path().absolute()}
    else:
        return {}
    return {
        path: _read_authenticated_sidecar_with_sha256(path)
        for path in map(Path, metadata.source_artifacts)
        if path.absolute() in shared and sidecar_path(path).exists()
    }


@numerical_observation()
def publish_staged_v3_from_metadata(
    staged_path: Path,
    final_path: Path,
    metadata: ArtifactSidecar,
) -> ArtifactSidecar:
    """Translate one legacy metadata builder into an authenticated v3 write."""

    cfg = metadata._cfg
    if not is_v3_config(cfg):
        raise ArtifactContractError("v3 publication requires its owning AppConfig")
    assert cfg is not None
    stage_key = _stage_key_for_path(cfg, final_path, metadata.producer)
    location = derive_canonical_location(cfg, final_path, stage_key=stage_key)
    if metadata.scope != location.scope:
        raise ArtifactContractError(
            f"declared scope {metadata.scope!r} does not match canonical "
            f"location scope {location.scope!r}: {final_path}"
        )
    if location.scope == ArtifactScope.BY_K.value:
        declared_counts = {int(value) for value in metadata.player_counts}
        if location.player_count not in declared_counts:
            raise ArtifactContractError(
                "canonical by_k location is absent from the declared player-count support"
            )
    versions, method_version = _versions(cfg, stage_key=stage_key, metadata=metadata)
    method = _typed_method(cfg, metadata, method_version=method_version)
    recover_interrupted_publication(final_path)
    shared_proposals = _shared_source_proposals(cfg, stage_key, metadata)
    sources, manifests, source_paths, manifest_paths, designs, controls = _capture_inputs(
        metadata, shared_proposals=shared_proposals
    )
    if cfg._run_lineage_sha256 is not None:
        designs["run_lineage_sha256"] = cfg._run_lineage_sha256
    if cfg._game_profile_sha256 is not None:
        designs["game_profile_sha256"] = cfg._game_profile_sha256
    for name in ("family_hash", "schedule_hash"):
        value = getattr(method, name)
        if value is not None:
            designs[name] = value
    ordered_roster = (metadata.method_contract.get("parameters") or {}).get(
        "ordered_builtin_roster_v1"
    )
    if (
        stage_key == "simulation"
        and method.procedure == "publish_strategy_manifest"
        and isinstance(ordered_roster, str)
    ):
        designs["ordered_builtin_roster_v1"] = ordered_roster
    if (
        stage_key == "rng_diagnostics"
        and method.procedure == "first_release_rng_evidence"
        and final_path == cfg.rng_preflight_dir() / "plan.json"
    ):
        plan = read_json_file_with_retry(staged_path)
        if plan.get("schema_version") == 2 and plan.get(
            "scientific_dependencies_v1"
        ) == cfg.stage_config_sha(stage_key):
            designs["preflight_design_v2"] = identity_sha256(plan)
    config_identity = producer_config_identity(cfg, stage_key)
    code = cfg._code_identity
    if code is None:
        code = resolve_code_identity(
            Path(__file__).resolve().parents[3],
            policy=CodeIdentityPolicy.DEVELOPMENT_DIRTY,
        )
    _bind_publication_science(
        cfg,
        stage_key,
        designs,
        method,
        versions,
        code,
        sources,
        manifests,
        source_paths,
        manifest_paths,
        path=final_path,
        shared_proposals=shared_proposals,
    )
    upstream = tuple(item.sha256 for item in sources) + tuple(item.sha256 for item in manifests)
    stage_identity = make_stage_identity(
        stage_key=stage_key,
        stage_cache_key_version=cfg.stage_cache_key_version(stage_key),
        stage_config=config_identity,
        versions=versions,
        code=code,
        method_contract=method,
        upstream_identity_sha256=upstream,
        immutable_design_identities=dict(sorted(designs.items())),
    )
    authenticated = publish_staged_authenticated_artifact_atomic(
        staged_path,
        final_path,
        cfg=cfg,
        location=location,
        stage_identity=stage_identity,
        method_contract=method,
        format_identity=_format_identity(final_path, staged_path),
        sources=sources,
        manifest_roots=manifests,
        source_paths=source_paths,
        manifest_paths=manifest_paths,
        control_paths=controls,
        validate_unbound_sources=True,
    )
    return _compatibility_view(final_path, metadata=metadata, authenticated=authenticated)


def native_manifest_contract(
    path: Path,
    *,
    cfg: AppConfig,
    stage_key: str,
    source_paths: list[Path],
    operation: str,
    player_counts: list[int],
) -> tuple[ArtifactSidecar, VersionIdentity, MethodContract]:
    """Resolve the typed method and versions for a native shard inventory."""

    synthetic = ArtifactSidecar(
        artifact_contract_version=3,
        estimand_version=ESTIMAND_VERSION,
        schema_version=DERIVED_SCHEMA_VERSION,
        artifact_name=path.name,
        producer=stage_key,
        scope=(
            ArtifactScope.DIAGNOSTICS.value
            if stage_key == "simulation"
            else ArtifactScope.BY_K.value
        ),
        source_scope=ArtifactScope.DIAGNOSTICS.value,
        operation=operation,
        method_contract={"kind": "operation", "procedure": operation},
        baseline="coordinate_identity",
        weighted_quantity="immutable_shard_inventory",
        k_aggregation_method="none",
        k_weights=None,
        support_count_role="coordinate_sorted_shards",
        uncertainty_method="none",
        replication_unit="manifest_coordinate",
        conditioning="unconditional",
        consistency_columns=[],
        source_artifacts=[str(item) for item in source_paths],
        grouping_keys=[],
        player_counts=player_counts,
        required_player_counts=player_counts,
        missing_cell_policy="fail",
        seed_scope="single_root",
        rng_scheme_version=RNG_SCHEME_VERSION,
        config_hash=cfg.config_sha or "",
        input_manifest_hashes=[],
        code_revision="authenticated_v3",
        _cfg=cfg,
    )
    versions, method_version = _versions(
        cfg,
        stage_key=stage_key,
        metadata=synthetic,
    )
    method = _typed_method(cfg, synthetic, method_version=method_version)
    return synthetic, versions, method


@numerical_observation()
def publish_native_manifest_v3(
    path: Path,
    *,
    cfg: AppConfig,
    stage_key: str,
    entries: list[ManifestEntry],
    source_paths: list[Path],
    operation: str,
    player_counts: list[int],
    native_records: Sequence[Mapping[str, Any]] | None = None,
    member_science: str | None = None,
    member_dependencies: Mapping[str, str] | None = None,
) -> None:
    """Publish native manifest bytes with a coordinate-sorted immutable root."""
    location = derive_canonical_location(cfg, path, stage_key=stage_key)
    recover_interrupted_publication(path, manifest=True)
    synthetic, versions, method = native_manifest_contract(
        path,
        cfg=cfg,
        stage_key=stage_key,
        source_paths=source_paths,
        operation=operation,
        player_counts=player_counts,
    )
    sources, manifests, captured_source_paths, _, designs, controls = _capture_inputs(synthetic)
    if cfg._run_lineage_sha256 is not None:
        designs["run_lineage_sha256"] = cfg._run_lineage_sha256
    if cfg._game_profile_sha256 is not None:
        designs["game_profile_sha256"] = cfg._game_profile_sha256
    if manifests:
        raise ArtifactContractError("native shard manifest sources must be ordinary artifacts")
    config_identity = producer_config_identity(cfg, stage_key)
    code = cfg._code_identity or resolve_code_identity(
        Path(__file__).resolve().parents[3],
        policy=CodeIdentityPolicy.DEVELOPMENT_DIRTY,
    )
    _bind_publication_science(
        cfg,
        stage_key,
        designs,
        method,
        versions,
        code,
        sources,
        manifests,
        captured_source_paths,
        {},
    )
    if member_science is None:
        # Generic callers supply authenticated member artifacts directly.
        by_content = {source.artifact.content_sha256: source for source in sources}
        if len(by_content) != len(sources) or any(
            entry.data_sha256 not in by_content
            or entry.sidecar_sha256 != by_content[entry.data_sha256].sidecar_sha256
            for entry in entries
        ):
            raise ArtifactContractError(
                "Missing scientific producer for immutable manifest members"
            )
        member_science = identity_sha256(
            [
                (e.coordinate, e.data_sha256, e.schema_fingerprint_sha256)
                for e in sorted(entries, key=lambda e: e.coordinate)
            ]
        )
    if member_dependencies:
        designs.update(member_dependencies)
    designs["manifest_members_v1"] = member_science
    stage_identity = make_stage_identity(
        stage_key=stage_key,
        stage_cache_key_version=cfg.stage_cache_key_version(stage_key),
        stage_config=config_identity,
        versions=versions,
        code=code,
        method_contract=method,
        upstream_identity_sha256=tuple(item.sha256 for item in sources),
        immutable_design_identities=dict(sorted(designs.items())),
    )

    def _write_native(staged: Path) -> None:
        if native_records is not None:
            with staged.open("wb") as handle:
                for record in native_records:
                    handle.write(canonical_json_bytes(dict(record)) + b"\n")
            return
        with path.open("rb") as source, staged.open("wb") as destination:
            shutil.copyfileobj(source, destination, length=1024 * 1024)

    publish_immutable_manifest_bytes_atomic(
        path,
        cfg=cfg,
        location=location,
        stage_identity=stage_identity,
        entries=entries,
        write_data=_write_native,
        sources=sources,
        source_paths=captured_source_paths,
        control_paths=controls,
    )


def _compatibility_view(
    path: Path,
    *,
    metadata: ArtifactSidecar | None = None,
    authenticated: AuthenticatedSidecar | None = None,
) -> ArtifactSidecar:
    loaded = authenticated or validate_authenticated_artifact_unbound(
        path, validate_provenance=False
    )
    method = loaded.method_contract
    location = loaded.artifact.location
    template = metadata
    return ArtifactSidecar(
        artifact_contract_version=3,
        estimand_version=loaded.versions.estimand_version,
        schema_version=loaded.versions.schema_version,
        artifact_name=path.name,
        producer=location.stage_key if template is None else template.producer,
        scope=location.scope,
        source_scope=method.source_scope or location.scope,
        operation=loaded.artifact.logical_operation,
        method_contract={
            "kind": "operation",
            "procedure": loaded.artifact.logical_operation,
            "parameters": {"method_version": method.method_version},
        },
        baseline=method.baseline,
        weighted_quantity=method.weighted_quantity,
        k_aggregation_method=method.k_aggregation_method,
        k_weights=(
            None
            if method.k_weights is None
            else {str(key): value for key, value in method.k_weights}
        ),
        support_count_role=method.support_count_role,
        uncertainty_method=method.uncertainty_method,
        replication_unit=method.replication_unit,
        conditioning=method.conditioning,
        consistency_columns=list(method.consistency_columns),
        source_artifacts=[],
        grouping_keys=list(method.grouping_keys),
        player_counts=list(method.player_counts),
        required_player_counts=list(method.required_player_counts),
        missing_cell_policy=method.missing_cell_policy,
        seed_scope=method.seed_scope,
        rng_scheme_version=loaded.versions.rng_scheme_version,
        config_hash=loaded.stage_identity.stage_config.sha256,
        input_manifest_hashes=[item.manifest_sha256 for item in loaded.manifest_roots],
        code_revision=loaded.stage_identity.code.commit,
        artifact_sha256=loaded.artifact.content_sha256,
        artifact_size_bytes=loaded.artifact.byte_length,
        _cfg=None,
    )


def validate_v3_compat(
    path: Path | str,
    *,
    expected: Mapping[str, Any] | None = None,
) -> ArtifactSidecar:
    """Fully validate v3 bytes/schema, then expose the retiring v2 read view."""

    artifact = Path(path)
    metadata = _compatibility_view(artifact)
    for key, wanted in (expected or {}).items():
        if key == "method_contract" and isinstance(wanted, Mapping):
            loaded = validate_authenticated_artifact_unbound(
                artifact,
                validate_provenance=False,
            )
            if loaded.method_contract.semantic_contract_sha256 != identity_sha256(wanted):
                raise ArtifactContractError(
                    f"incompatible sidecar for {artifact}: method contract differs"
                )
            continue
        if not hasattr(metadata, key):
            raise ArtifactContractError(f"unknown sidecar expectation: {key}")
        actual = getattr(metadata, key)
        if actual != wanted:
            raise ArtifactContractError(
                f"incompatible sidecar for {artifact}: {key}={actual!r}, expected {wanted!r}"
            )
    return metadata


def _expanded_files(paths: list[Path]) -> list[Path]:
    expanded: list[Path] = []
    for path in paths:
        if path.is_dir():
            expanded.extend(
                child
                for child in sorted(path.rglob("*"), key=lambda item: item.as_posix())
                if child.is_file()
                and not child.name.endswith(".sidecar.json")
                and not child.name.endswith(".done.json")
                and not child.name.startswith("._")
            )
        else:
            expanded.append(path)
    unique = {path.resolve(): path for path in expanded}
    return [unique[key] for key in sorted(unique, key=str)]


def _input_designs(paths: list[Path]) -> dict[str, str]:
    designs: dict[str, str] = {}
    for index, path in enumerate(_expanded_files(paths)):
        if path.is_file():
            designs[f"input:{index:04d}:{path.name}"] = sha256_file(path)
    return designs


def _root_owned_candidate(
    cfg: AppConfig,
    root: Path,
    location: CanonicalArtifactLocation,
) -> Path | None:
    for parent in getattr(cfg, "_source_root_configs", ()):
        if parent.results_root == root:
            try:
                return location.path(parent)
            except (KeyError, ValueError):
                return None
    if location.stage_key == "simulation":
        return root / location.relative_path
    folder = cfg.root_input_stage_folder(location.stage_key)
    if folder is None:
        return None
    scope_parts = [location.scope]
    if location.scope == ArtifactScope.BY_K.value:
        if location.player_count is None:
            return None
        scope_parts.append(f"{location.player_count}p")
    return root / cfg.io.analysis_subdir / folder / Path(*scope_parts) / location.relative_path


def _find_root_owned_source(
    cfg: AppConfig,
    source: SourceArtifactIdentity,
    roots: Sequence[Path],
    verification: _CompletionVerification,
) -> Path | None:
    """Resolve an authenticated root source only within the declared pair root."""

    candidates: list[Path] = []
    for root in roots:
        candidate = _root_owned_candidate(cfg, root, source.artifact.location)
        if candidate is None or not candidate.is_file():
            continue
        try:
            current = verification.source(
                candidate,
                logical_role=source.logical_role,
            )
        except Exception:
            continue
        if current == source:
            candidates.append(candidate)
    return candidates[0] if len(candidates) == 1 else None


def _find_root_owned_manifest(
    cfg: AppConfig,
    manifest: ManifestRootIdentity,
    roots: Sequence[Path],
    verification: _CompletionVerification,
) -> tuple[Path, Path] | None:
    candidates: list[tuple[Path, Path]] = []
    for root in roots:
        candidate = _root_owned_candidate(cfg, root, manifest.location)
        if candidate is None:
            continue
        adjacent = sidecar_path(candidate)
        if not candidate.is_file() or not adjacent.is_file():
            continue
        try:
            loaded, sidecar_sha = verification.sidecar(candidate)
        except Exception:
            continue
        if (
            isinstance(loaded, ImmutableManifestSidecar)
            and loaded.location == manifest.location
            and verification.manifest_sha256(candidate) == manifest.manifest_sha256
            and sidecar_sha == manifest.sidecar_sha256
            and loaded.sidecar_contract_sha256 == manifest.sidecar_contract_sha256
            and loaded.summary == manifest.summary
        ):
            candidates.append((candidate, adjacent))
    return candidates[0] if len(candidates) == 1 else None


def _require_current_output_versions(
    versions: VersionIdentity,
    *,
    cfg: AppConfig,
    stage_key: str,
    metadata: ArtifactSidecar | None = None,
) -> None:
    """Keep version rejection independent of the retired public selectors."""

    current = {
        "artifact_contract_version": ARTIFACT_CONTRACT_VERSION,
        "rng_scheme_version": RNG_SCHEME_VERSION,
        "outcome_schema_version": OUTCOME_SCHEMA_VERSION,
        "schema_version": DERIVED_SCHEMA_VERSION,
        "estimand_version": ESTIMAND_VERSION,
        "conditioning_version": CONDITIONING_VERSION,
    }
    if any(getattr(versions, key) != value for key, value in current.items()):
        raise ArtifactContractError(f"artifact version identity is stale for {stage_key}")
    if (
        versions.method_versions.get("configuration_schema_version")
        != cfg.freshness_key()["configuration_schema_version"]
    ):
        raise ArtifactContractError(f"artifact configuration schema is stale for {stage_key}")
    if metadata is not None:
        expected, _method_version = _method_versions(cfg, stage_key=stage_key, metadata=metadata)
        # The compatibility view retains an operation's typed method version,
        # which need not equal the enclosing stage's operation-version marker.
        # Validate implementation-owned named methods and protocol versions.
        if any(
            versions.method_versions.get(key) != value
            for key, value in expected.items()
            if key != "method_version" and not key.endswith("_operation_method_version")
        ):
            raise ArtifactContractError(
                f"artifact method/version identity is stale for {stage_key}"
            )


def require_authenticated_output_versions(
    cfg: AppConfig, path: Path, sidecar: AuthenticatedSidecar
) -> None:
    _require_current_output_versions(
        sidecar.versions,
        cfg=cfg,
        stage_key=sidecar.stage_identity.stage_key,
        metadata=_compatibility_view(path, authenticated=sidecar),
    )


def completion_producer_identity(
    cfg: AppConfig,
    stage_key: str,
    versions: VersionIdentity,
    output_sidecars: Mapping[str, str],
    code: CodeIdentity,
) -> StageIdentity:
    """Reconstruct a completion from its producer and exact live output inventory."""
    designs = dict(output_sidecars)
    # Exact output-sidecar hashes retain their original producer lineages.
    # A later invocation may validate those publications under a new lifecycle.
    if stage_key == "reporting":
        designs["release_profile_v1"] = identity_sha256(cfg.profile)
    if cfg._game_profile_sha256 is not None:
        designs["game_profile_sha256"] = cfg._game_profile_sha256
    config_identity = producer_config_identity(cfg, stage_key)
    designs["stage_dependencies_v1"] = cfg.stage_config_sha(stage_key)
    method_version = next(iter(versions.method_versions.values()))
    method = MethodContract(
        procedure=f"{stage_key}_authenticated_completion",
        method_version=method_version,
        baseline="stage_output_inventory",
        replication_unit="stage_run",
        conditioning="authenticated_complete_outputs",
        root_seeds=tuple(sorted({int(value) for value in cfg.sim.seed_list or [cfg.sim.seed]})),
        player_counts=tuple(sorted({int(value) for value in cfg.sim.n_players_list})),
        required_player_counts=tuple(sorted({int(value) for value in cfg.sim.n_players_list})),
    )
    return make_stage_identity(
        stage_key=stage_key,
        stage_cache_key_version=cfg.stage_cache_key_version(stage_key),
        stage_config=config_identity,
        versions=versions,
        code=code,
        method_contract=method,
        upstream_identity_sha256=(),
        immutable_design_identities=dict(sorted(designs.items())),
    )


def _completion_contract(
    cfg: AppConfig,
    *,
    stage_key: str,
    inputs: list[Path],
    outputs: list[Path],
    verification: _CompletionVerification,
    deep_verify_outputs: bool = True,
) -> tuple[
    StageIdentity,
    tuple[CompletionOutputIdentity, ...],
    tuple[CanonicalArtifactLocation, ...],
    dict[str, Path],
    dict[str, tuple[Path, Path]],
]:
    output_files = _expanded_files(outputs)
    if not output_files:
        raise ArtifactContractError("authenticated completion requires stage outputs")
    output_identities: list[CompletionOutputIdentity] = []
    locations: list[CanonicalArtifactLocation] = []
    sidecars: list[AuthenticatedSidecar] = []
    first_manifest_versions: VersionIdentity | None = None
    # Every ordinary input or immutable manifest is already bound by each
    # output sidecar's typed provenance. Completion identity must be
    # reconstructible from its authoritative output inventory alone because
    # stage-health consumers intentionally do not rediscover ad-hoc input
    # lists.
    designs: dict[str, str] = {}
    for path in output_files:
        adjacent = sidecar_path(path)
        if not adjacent.is_file():
            raise ArtifactContractError(
                f"authenticated completion requires a valid sidecar for {path}"
            )
        sidecar, sidecar_sha = verification.sidecar(path)
        if sidecar is None:
            raise ArtifactContractError(
                f"contract-v2 artifact cannot satisfy v3 completion: {path}"
            )
        if isinstance(sidecar, ImmutableManifestSidecar):
            manifest = sidecar
            if first_manifest_versions is None:
                first_manifest_versions = manifest.stage_identity.versions
            _require_current_output_versions(
                manifest.stage_identity.versions, cfg=cfg, stage_key=stage_key
            )
            location = derive_canonical_location(cfg, path, stage_key=stage_key)
            if manifest.location != location:
                raise ArtifactContractError(f"manifest scope/path identity mismatch: {path}")
            root = ManifestRootIdentity(
                logical_role=_manifest_role(manifest),
                location=manifest.location,
                manifest_sha256=manifest.manifest_sha256,
                sidecar_sha256=sidecar_sha,
                sidecar_contract_sha256=manifest.sidecar_contract_sha256,
                summary=manifest.summary,
            )
            output_identities.append(
                CompletionOutputIdentity(
                    artifact=None,
                    manifest=root,
                    sidecar_sha256=sidecar_sha,
                )
            )
            locations.append(location)
            designs[f"output:{location.relative_path}"] = sidecar_sha
            continue
        sidecar = verification.artifact(path, deep=deep_verify_outputs)
        require_authenticated_output_versions(cfg, path, sidecar)
        location = derive_canonical_location(cfg, path, stage_key=stage_key)
        if sidecar.artifact.location != location:
            raise ArtifactContractError(f"artifact scope/path identity mismatch: {path}")
        sidecars.append(sidecar)
        output_identities.append(
            CompletionOutputIdentity(
                artifact=sidecar.artifact,
                sidecar_sha256=sidecar_sha,
            )
        )
        locations.append(location)
        designs[f"output:{location.relative_path}"] = sidecar_sha

    versions = sidecars[0].versions if sidecars else first_manifest_versions
    assert versions is not None
    stage_identity = completion_producer_identity(
        cfg, stage_key, versions, designs, producer_code_identity(cfg)
    )

    candidate_paths = _expanded_files([*inputs, *output_files])
    source_paths: dict[str, Path] = {}
    manifest_paths: dict[str, tuple[Path, Path]] = {}
    for path in candidate_paths:
        adjacent = sidecar_path(path)
        if not adjacent.is_file():
            continue
        sidecar, _ = verification.sidecar(path)
        if sidecar is None:
            continue
        if isinstance(sidecar, ImmutableManifestSidecar):
            manifest_paths[_manifest_role(sidecar)] = (path, adjacent)
        else:
            sidecar = verification.artifact(path, deep=deep_verify_outputs)
            source_paths[_source_role(sidecar)] = path

    @cache
    def roots() -> list[Path]:
        declared = getattr(cfg, "_source_root_configs", ())
        if declared:
            return [parent.results_root for parent in declared]
        pair_root = cfg.analysis_dir.parent
        if not pair_root.is_dir():
            return []
        verification.watch(pair_root)
        return [path for path in pair_root.iterdir() if path.is_dir()]

    for output_sidecar in sidecars:
        for source in output_sidecar.source_artifacts:
            if source.logical_role in source_paths:
                continue
            try:
                candidate = source.artifact.location.path(cfg)
            except (KeyError, ValueError):
                candidate = None
            if candidate is not None and candidate.is_file():
                current = verification.source(
                    candidate,
                    logical_role=source.logical_role,
                )
                if current == source:
                    source_paths[source.logical_role] = candidate
                    continue
            root_candidate = _find_root_owned_source(cfg, source, roots(), verification)
            if root_candidate is not None:
                source_paths[source.logical_role] = root_candidate
        for manifest_root in output_sidecar.manifest_roots:
            if manifest_root.logical_role in manifest_paths:
                continue
            try:
                manifest_candidate: Path | None = manifest_root.location.path(cfg)
            except (KeyError, ValueError):
                manifest_candidate = None
            manifest_adjacent = (
                sidecar_path(manifest_candidate) if manifest_candidate is not None else None
            )
            if (
                manifest_candidate is not None
                and manifest_adjacent is not None
                and manifest_candidate.is_file()
                and manifest_adjacent.is_file()
            ):
                manifest_paths[manifest_root.logical_role] = (
                    manifest_candidate,
                    manifest_adjacent,
                )
                continue
            root_manifest_candidate = _find_root_owned_manifest(
                cfg, manifest_root, roots(), verification
            )
            if root_manifest_candidate is not None:
                manifest_paths[manifest_root.logical_role] = root_manifest_candidate

    ordered = tuple(sorted(output_identities, key=lambda item: canonical_json_bytes(item.location)))
    ordered_locations = tuple(sorted(locations, key=canonical_json_bytes))
    return (
        stage_identity,
        ordered,
        ordered_locations,
        source_paths,
        manifest_paths,
    )


@numerical_observation()
def write_v3_stage_completion(
    done_path: Path,
    *,
    cfg: AppConfig,
    stage_key: str,
    inputs: list[Path],
    outputs: list[Path],
    status: str,
) -> None:
    """Publish completion last, after every declared output authenticates."""

    if status not in {"success", "blocked_by_cap"}:
        raise ArtifactContractError(
            "v3 release stages publish only authenticated success or blocked-by-cap state"
        )
    deep_verify_outputs = stage_key != "simulation"
    stage_identity, identities, locations, source_paths, manifest_paths = _completion_contract(
        cfg,
        stage_key=stage_key,
        inputs=inputs,
        outputs=outputs,
        verification=_CompletionVerification(),
        deep_verify_outputs=deep_verify_outputs,
    )
    completion = AuthenticatedCompletion(
        lifecycle_contract_version=LIFECYCLE_CONTRACT_VERSION,
        stage_identity_sha256=stage_identity.sha256,
        state=(
            CompletionState.COMPLETE_VALID.value
            if status == "success"
            else CompletionState.BLOCKED_BY_CAP.value
        ),
        outputs=identities,
        completion_producer_v1=stage_identity.code,
    )
    # Read the graph afresh after staging the stamp, before making success observable.
    validation_fd, temporary = make_staged_path(
        done_path,
        prefix=f".{done_path.name}.validation_",
        temp_dir=cfg.io.temp_dir,
    )
    os.close(validation_fd)
    try:
        write_authenticated_completion_atomic(
            temporary,
            completion,
            temp_dir=cfg.io.temp_dir,
        )
        state = classify_authenticated_lifecycle(
            temporary,
            cfg=cfg,
            expected_stage_identity=stage_identity,
            required_locations=locations,
            source_paths=source_paths,
            manifest_paths=manifest_paths,
            deep_verify_artifacts=deep_verify_outputs,
        )
        expected_state = (
            CompletionState.COMPLETE_VALID
            if status == "success"
            else CompletionState.BLOCKED_BY_CAP
        )
        if state is not expected_state:
            raise ArtifactContractError(
                f"stage outputs did not authenticate before completion: {stage_key}"
            )
    finally:
        temporary.unlink(missing_ok=True)
    write_authenticated_completion_atomic(
        done_path,
        completion,
        temp_dir=cfg.io.temp_dir,
    )


@numerical_observation()
def resolve_v3_stage_state(
    done_path: Path,
    *,
    cfg: AppConfig,
    stage_key: str,
    inputs: list[Path],
    outputs: list[Path],
    partial_paths: list[Path],
    cap_reached: bool,
) -> CompletionState:
    """Classify a v3 lifecycle; old schema-4/v2 evidence is always stale."""

    if cap_reached:
        return CompletionState.BLOCKED_BY_CAP
    if not done_path.exists():
        materialized = any(path.exists() for path in [*outputs, *partial_paths])
        return CompletionState.PARTIAL_RESUMABLE if materialized else CompletionState.NOT_STARTED
    try:
        verification = _CompletionVerification(stage_resolution=True)
        verification.watch(done_path)
        completion = load_authenticated_completion(done_path)
        if not outputs:
            outputs = [item.location.path(cfg) for item in completion.outputs]
        deep_verify_outputs = stage_key != "simulation"
        stage_identity, _, locations, source_paths, manifest_paths = _completion_contract(
            cfg,
            stage_key=stage_key,
            inputs=inputs,
            outputs=outputs,
            verification=verification,
            deep_verify_outputs=deep_verify_outputs,
        )
    except Exception:
        return CompletionState.COMPLETE_STALE
    return _classify_loaded_completion(
        completion,
        cfg=cfg,
        expected_stage_identity=stage_identity,
        required_locations=locations,
        source_paths=source_paths,
        manifest_paths=manifest_paths,
        deep_verify_artifacts=deep_verify_outputs,
        verification=verification,
    )


__all__ = [
    "CapturedV3Inputs",
    "capture_v3_inputs",
    "is_v3_config",
    "publish_staged_v3_from_metadata",
    "publish_native_manifest_v3",
    "resolve_v3_stage_state",
    "validate_v3_compat",
    "write_v3_stage_completion",
]
