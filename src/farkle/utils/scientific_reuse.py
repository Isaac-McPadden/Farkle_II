"""Compare authenticated producer evidence against the current invocation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

from farkle.config import AppConfig
from farkle.utils.authenticated_contract import (
    ArtifactMismatchError,
    CodeIdentity,
    StageIdentity,
    load_authenticated_sidecar,
)
from farkle.utils.scientific_dependencies import stage_producer
from farkle.utils.scientific_invocation import current, dependency_key


def closure(stage: StageIdentity) -> dict[str, str]:
    return {k: v for k, v in stage.immutable_design_identities.items() if k.startswith("reuse_v1/")}


def common_strategy_roster(stages: Iterable[StageIdentity]) -> str | None:
    """Recover the ordered mapping shared by the roster-bearing scientific inputs."""
    identities = {
        roster
        for stage in stages
        if (roster := stage.immutable_design_identities.get("ordered_builtin_roster_v1"))
    }
    if len(identities) > 1:
        raise ArtifactMismatchError(
            "Scientific inputs have different strategy rosters or ID mappings"
        )
    return next(iter(identities), None)


def require_common_strategy_roster(
    cfg: AppConfig, paths: Iterable[Path], *, check_producers: bool = False
) -> None:
    """Compare population inputs before combining IDs or reusing a completed reduction."""
    sources = [load_authenticated_sidecar(path) for path in paths]
    if check_producers:
        from farkle.utils.authenticated_contract import producer_code_identity
        from farkle.utils.release_identity import scientific_artifact_binding

        code = producer_code_identity(cfg)
        for source in sources:
            scientific_artifact_binding(source, code)
    stages = [source.stage_identity for source in sources]
    roster = common_strategy_roster(stages)
    if roster is None and not cfg.strategy_manifest_root_path().exists():
        return
    from farkle.utils.frozen_h2h import validated_root_strategy_manifest

    active = validated_root_strategy_manifest(cfg).stage_identity
    key = "ordered_builtin_roster_v1"
    if any(
        stage.immutable_design_identities.get(key) != active.immutable_design_identities.get(key)
        for stage in stages
    ):
        raise ArtifactMismatchError(
            "Scientific input and active strategy manifest have different strategy rosters"
        )


def compatible_producer(stage: StageIdentity, code: CodeIdentity) -> bool:
    """Older sidecars retain the exact Git guard. Only a live pin admits another revision."""
    if stage.code != code:
        return launch_matches(stage)
    pin = current()
    # Older same-revision publications keep their original freshness contract.
    return pin is None or not closure(stage) or launch_matches(stage)


def launch_matches(stage: StageIdentity) -> bool:
    pin = current()
    return (
        pin is not None
        and has_scoped_producer_evidence(stage)
        and (closure(stage).items() <= pin.launch_digests.items())
    )


def has_scoped_producer_evidence(stage: StageIdentity) -> bool:
    """A cross-revision closure must contain the artifact's own producer digest."""
    roots = stage.stage_config.selected_config.get("sim.seed_list")
    if not isinstance(roots, (tuple, list)) or not roots:
        return False
    evidence = closure(stage)
    suffix = f"/{stage.stage_key}/" + ",".join(map(str, roots))
    own = stage.immutable_design_identities.get("stage_dependencies_v1")
    return any(k.endswith(suffix) and v == own for k, v in evidence.items())


def publication_closure(
    cfg: AppConfig,
    stage: str,
    dependencies: str,
    sources: Iterable[StageIdentity],
    *,
    classified_leaf: bool,
) -> Mapping[str, str]:
    pin = current()
    if pin is None:
        return {}
    key = dependency_key(stage_producer(cfg, stage), cfg.sim.seed_list or [cfg.sim.seed])
    if pin.launch_digests.get(key) != dependencies:
        return {}
    result = {key: dependencies}
    for source in sources:
        inherited = closure(source)
        if not launch_matches(source):
            return {}
        result.update(inherited)
        classified_leaf = True
    return result if classified_leaf else {}


# Root publications read by the pair contributions, plus their direct and
# transitive producer inputs. Rolling aggregate checkpoints remain resumable.
ROOT_INPUT_OPERATIONS = frozenset(
    {
        "publish_strategy_manifest",
        "publish_simulation_workload_plan",
        "publish_simulation_row_shard",
        "publish_simulation_shard_manifest",
        "ingest_simulation_rows",
        "ingest_simulation_rows_stream_manifest",
        "curate_game_rows",
        "aggregate_player_batch_statistics",
        "materialize_performance_batch_matrix",
        "materialize_root_stability_batch_matrix",
        "sequential_rating",
    }
)


def sealed_root_input(path: Path) -> bool:
    from farkle.utils.artifact_contract import read_json_file_with_retry, sidecar_path

    adjacent = sidecar_path(path)
    if not adjacent.exists():
        return False
    raw = read_json_file_with_retry(adjacent)
    return raw.get("artifact_contract_version") == 3 and (
        raw.get("method_contract", {}).get("procedure") in ROOT_INPUT_OPERATIONS
    )


def immutable_input_error(path: Path) -> ArtifactMismatchError:
    return ArtifactMismatchError(
        f"Immutable scientific input differs at {path}; use a new output root"
    )
