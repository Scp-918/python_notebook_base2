"""Optuna optimisation for grouped adaptive-filter protocol modes."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestRegressor

try:
    import optuna
    from optuna.samplers import TPESampler
except ModuleNotFoundError:  # pragma: no cover
    optuna = None
    TPESampler = None

from ..params import CascadeScheme, ProtocolParams, TargetScope
from .cascade_solver import ProtocolRunResult, run_protocol_trial
from .preprocess_protocol import ProtocolDataset
from .protocol_search_space import (
    ProtocolSearchSpace,
    ProtocolTrialParams,
    active_search_names,
    decode_protocol_search_space,
    default_protocol_search_space,
    options_for_filter,
)

__all__ = ["ProtocolModeResult", "optimise_all_protocol_modes", "optimise_protocol_mode"]

if optuna is not None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class ProtocolModeResult:
    """Optimisation result for one target scope / cascade / filter mode."""

    target_scope: TargetScope
    cascade_scheme: CascadeScheme
    adaptive_filter: str
    best_params: ProtocolTrialParams
    best_aae_bpm: float
    baseline_aae_bpm: float
    adaptive_aae_bpm: float
    baseline_acc_pct: float
    adaptive_acc_pct: float
    param_importance: dict[str, float]
    trial_history: list[dict[str, Any]]
    best_run: ProtocolRunResult
    best_repeat_idx: int
    n_trials: int
    n_repeats: int
    debug_mode: bool
    objective_mode: str = "aae"
    search_space: dict[str, list[Any]] = field(default_factory=dict)

    @property
    def mode_key(self) -> str:
        return f"{self.target_scope.value}__{self.cascade_scheme.value}__{self.adaptive_filter}"


def optimise_all_protocol_modes(
    dataset: ProtocolDataset,
    *,
    config: ProtocolParams | None = None,
    space: ProtocolSearchSpace | None = None,
    target_scopes: list[TargetScope] | None = None,
    cascade_schemes: list[CascadeScheme] | None = None,
    adaptive_filters: list[str] | None = None,
    cascade_train_budgets: dict[str, dict[str, int]] | None = None,
    on_progress: Any | None = None,
) -> list[ProtocolModeResult]:
    """Run all requested modes.

    中文注释：一个 mode 由 target_scope、cascade_scheme、adaptive_filter 三者
    唯一决定；每个参考源可单独覆盖 n_trials/n_repeats。
    """

    cfg = config or ProtocolParams()
    space = space or default_protocol_search_space()
    target_scopes = target_scopes or [TargetScope.MOTION_ONLY, TargetScope.MOTION_AND_RECOVERY]
    cascade_schemes = cascade_schemes or list(CascadeScheme)
    adaptive_filters = adaptive_filters or ["lms"]
    budgets = cascade_train_budgets or {}

    results: list[ProtocolModeResult] = []
    total = len(target_scopes) * len(cascade_schemes) * len(adaptive_filters)
    mode_idx = 0
    for scope in target_scopes:
        for scheme in cascade_schemes:
            budget = budgets.get(scheme.value, {})
            local_cfg = replace(
                cfg,
                max_iterations=int(budget.get("n_trials", cfg.max_iterations)),
                num_repeats=int(budget.get("n_repeats", cfg.num_repeats)),
            )
            for filt in adaptive_filters:
                mode_idx += 1
                payload = {
                    "stage": "optimization_mode",
                    "mode_idx": mode_idx,
                    "mode_current": mode_idx,
                    "mode_total": total,
                    "target_scope": scope.name,
                    "target_scope_value": scope.value,
                    "cascade_scheme": scheme.value,
                    "adaptive_filter": filt,
                }
                if on_progress is not None:
                    on_progress(payload)

                def _mode_progress(info: dict[str, Any], base: dict[str, Any] = payload) -> None:
                    if on_progress is not None:
                        on_progress({**base, **info})

                results.append(
                    optimise_protocol_mode(
                        dataset,
                        cascade_scheme=scheme,
                        target_scope=scope,
                        adaptive_filter=filt,
                        config=local_cfg,
                        space=space,
                        on_progress=_mode_progress,
                    )
                )
    return results


def optimise_protocol_mode(
    dataset: ProtocolDataset,
    *,
    cascade_scheme: CascadeScheme | str,
    target_scope: TargetScope | str,
    adaptive_filter: str = "lms",
    config: ProtocolParams | None = None,
    space: ProtocolSearchSpace | None = None,
    on_progress: Any | None = None,
) -> ProtocolModeResult:
    """Optimise one mode with Optuna TPE or deterministic random fallback."""

    cfg = config or ProtocolParams()
    space = space or default_protocol_search_space()
    scheme = CascadeScheme(cascade_scheme)
    scope = TargetScope(target_scope)
    filt = str(adaptive_filter)
    search_names = active_search_names(space, filt)

    if optuna is None or TPESampler is None:
        return _optimise_protocol_mode_random(
            dataset,
            cascade_scheme=scheme,
            target_scope=scope,
            adaptive_filter=filt,
            config=cfg,
            space=space,
            search_names=search_names,
            on_progress=on_progress,
        )

    best_value = float("inf")
    best_params = _default_trial_params(space, filt)
    best_repeat_idx = 0
    history: list[dict[str, Any]] = []
    cache: dict[tuple[tuple[str, Any], ...], ProtocolRunResult] = {}
    mode_key = f"{scope.value}__{scheme.value}__{filt}"

    for repeat_idx in range(int(cfg.num_repeats)):
        sampler = TPESampler(
            seed=int(cfg.random_state) + repeat_idx,
            n_startup_trials=min(int(cfg.num_seed_points), int(cfg.max_iterations)),
        )
        study = optuna.create_study(direction="minimize", sampler=sampler)
        best_seen = float("inf")

        def _objective(trial: optuna.trial.Trial) -> float:
            nonlocal best_seen
            idx_map = {name: trial.suggest_int(name, 0, len(options_for_filter(space, name, filt)) - 1) for name in search_names}
            trial_params = decode_protocol_search_space(
                space,
                idx_map,
                adaptive_filter=filt,
                mode_key=mode_key,
                repeat_idx=repeat_idx,
                random_state=int(cfg.random_state),
            )
            run = _cached_run(cache, dataset, scheme, scope, filt, trial_params)
            value = _objective_value(run, cfg.objective_mode, float(cfg.penalty_value))
            best_seen = min(best_seen, value)
            row = _history_row(repeat_idx, trial.number, value, run, trial_params, cfg.objective_mode, best_seen)
            history.append(row)
            trial.set_user_attr("decoded", trial_params.to_dict())
            trial.set_user_attr("reason", run.reason)
            if on_progress is not None:
                on_progress(
                    {
                        "stage": "optimization",
                        "target_scope": scope.name,
                        "target_scope_value": scope.value,
                        "cascade_scheme": scheme.value,
                        "adaptive_filter": filt,
                        "repeat_idx": repeat_idx + 1,
                        "repeat_total": int(cfg.num_repeats),
                        "trial_idx": trial.number + 1,
                        "trial_total": int(cfg.max_iterations),
                        "objective_mode": cfg.objective_mode,
                        "objective_value": value,
                        "aae_bpm": row["aae_bpm"],
                        "accuracy_pct": row["accuracy_pct"],
                        "best_so_far": best_seen,
                    }
                )
            return value

        study.optimize(_objective, n_trials=int(cfg.max_iterations), show_progress_bar=False)
        if study.best_value < best_value:
            best_value = float(study.best_value)
            best_repeat_idx = repeat_idx
            best_params = ProtocolTrialParams(**study.best_trial.user_attrs.get("decoded", {}))

    best_run = run_protocol_trial(dataset, scheme, scope, best_params, adaptive_filter=filt)
    if best_run.success:
        best_value = _objective_value(best_run, cfg.objective_mode, float(cfg.penalty_value))
    else:
        best_value = float(cfg.penalty_value)
    return _make_result(scope, scheme, filt, best_params, best_run, best_value, history, best_repeat_idx, cfg, space, search_names)


def _optimise_protocol_mode_random(
    dataset: ProtocolDataset,
    *,
    cascade_scheme: CascadeScheme,
    target_scope: TargetScope,
    adaptive_filter: str,
    config: ProtocolParams,
    space: ProtocolSearchSpace,
    search_names: list[str],
    on_progress: Any | None,
) -> ProtocolModeResult:
    """Random-search fallback when Optuna is unavailable."""

    best_value = float("inf")
    best_params = _default_trial_params(space, adaptive_filter)
    best_repeat_idx = 0
    history: list[dict[str, Any]] = []
    cache: dict[tuple[tuple[str, Any], ...], ProtocolRunResult] = {}
    mode_key = f"{target_scope.value}__{cascade_scheme.value}__{adaptive_filter}"

    for repeat_idx in range(int(config.num_repeats)):
        rng = np.random.default_rng(int(config.random_state) + repeat_idx)
        best_seen = float("inf")
        for trial_idx in range(int(config.max_iterations)):
            idx_map = {name: int(rng.integers(0, len(options_for_filter(space, name, adaptive_filter)))) for name in search_names}
            params = decode_protocol_search_space(
                space,
                idx_map,
                adaptive_filter=adaptive_filter,
                mode_key=mode_key,
                repeat_idx=repeat_idx,
                random_state=int(config.random_state),
            )
            run = _cached_run(cache, dataset, cascade_scheme, target_scope, adaptive_filter, params)
            value = _objective_value(run, config.objective_mode, float(config.penalty_value))
            best_seen = min(best_seen, value)
            history.append(_history_row(repeat_idx, trial_idx, value, run, params, config.objective_mode, best_seen))
            if value < best_value:
                best_value = value
                best_params = params
                best_repeat_idx = repeat_idx
            if on_progress is not None:
                on_progress(
                    {
                        "stage": "optimization",
                        "target_scope": target_scope.name,
                        "target_scope_value": target_scope.value,
                        "cascade_scheme": cascade_scheme.value,
                        "adaptive_filter": adaptive_filter,
                        "repeat_idx": repeat_idx + 1,
                        "repeat_total": int(config.num_repeats),
                        "trial_idx": trial_idx + 1,
                        "trial_total": int(config.max_iterations),
                        "objective_mode": config.objective_mode,
                        "objective_value": value,
                        "aae_bpm": float(run.adaptive_aae_bpm),
                        "accuracy_pct": float(run.adaptive_acc_pct),
                        "best_so_far": best_seen,
                        "optimizer": "random_fallback",
                    }
                )

    best_run = run_protocol_trial(dataset, cascade_scheme, target_scope, best_params, adaptive_filter=adaptive_filter)
    if best_run.success:
        best_value = _objective_value(best_run, config.objective_mode, float(config.penalty_value))
    else:
        best_value = float(config.penalty_value)
    return _make_result(
        target_scope,
        cascade_scheme,
        adaptive_filter,
        best_params,
        best_run,
        best_value,
        history,
        best_repeat_idx,
        config,
        space,
        search_names,
    )


def _cached_run(
    cache: dict[tuple[tuple[str, Any], ...], ProtocolRunResult],
    dataset: ProtocolDataset,
    scheme: CascadeScheme,
    scope: TargetScope,
    adaptive_filter: str,
    params: ProtocolTrialParams,
) -> ProtocolRunResult:
    key = tuple(sorted(params.to_dict().items())) + (("adaptive_filter", adaptive_filter),)
    run = cache.get(key)
    if run is None:
        run = run_protocol_trial(dataset, scheme, scope, params, adaptive_filter=adaptive_filter)
        cache[key] = run
    return run


def _history_row(
    repeat_idx: int,
    trial_idx: int,
    value: float,
    run: ProtocolRunResult,
    params: ProtocolTrialParams,
    objective_mode: str,
    best_seen: float,
) -> dict[str, Any]:
    return {
        "repeat_idx": int(repeat_idx),
        "trial_idx": int(trial_idx),
        "value": float(value),
        "objective_value": float(value),
        "objective_mode": str(objective_mode),
        "aae_bpm": float(run.adaptive_aae_bpm),
        "accuracy_pct": float(run.adaptive_acc_pct),
        "best_so_far": float(best_seen),
        "params": params.to_dict(),
        "success": bool(run.success),
        "reason": run.reason,
    }


def _make_result(
    scope: TargetScope,
    scheme: CascadeScheme,
    adaptive_filter: str,
    best_params: ProtocolTrialParams,
    best_run: ProtocolRunResult,
    best_value: float,
    history: list[dict[str, Any]],
    best_repeat_idx: int,
    cfg: ProtocolParams,
    space: ProtocolSearchSpace,
    search_names: list[str],
) -> ProtocolModeResult:
    return ProtocolModeResult(
        target_scope=scope,
        cascade_scheme=scheme,
        adaptive_filter=adaptive_filter,
        best_params=best_params,
        best_aae_bpm=float(best_run.adaptive_aae_bpm if best_run.success else best_value),
        baseline_aae_bpm=float(best_run.baseline_aae_bpm),
        adaptive_aae_bpm=float(best_run.adaptive_aae_bpm),
        baseline_acc_pct=float(best_run.baseline_acc_pct),
        adaptive_acc_pct=float(best_run.adaptive_acc_pct),
        param_importance=_parameter_importance(history, search_names, cfg),
        trial_history=history,
        best_run=best_run,
        best_repeat_idx=int(best_repeat_idx),
        n_trials=int(cfg.max_iterations),
        n_repeats=int(cfg.num_repeats),
        debug_mode=bool(cfg.debug_mode),
        objective_mode=str(cfg.objective_mode),
        search_space={name: options_for_filter(space, name, adaptive_filter) for name in search_names},
    )


def _default_trial_params(space: ProtocolSearchSpace, adaptive_filter: str) -> ProtocolTrialParams:
    values = {name: options_for_filter(space, name, adaptive_filter)[0] for name in active_search_names(space, adaptive_filter)}
    values["adaptive_filter"] = adaptive_filter
    return ProtocolTrialParams(**values)


def _objective_value(run: ProtocolRunResult, objective_mode: str, penalty_value: float) -> float:
    if str(objective_mode).lower() == "accuracy":
        value = 100.0 - float(run.adaptive_acc_pct)
    else:
        value = float(run.adaptive_aae_bpm)
    return value if np.isfinite(value) else float(penalty_value)


def _parameter_importance(history: list[dict[str, Any]], names: list[str], cfg: ProtocolParams) -> dict[str, float]:
    """Estimate parameter importance from successful finite trials."""

    rows: list[list[float]] = []
    targets: list[float] = []
    for item in history:
        value = float(item["objective_value"])
        if not np.isfinite(value) or value >= float(cfg.penalty_value):
            continue
        params = item["params"]
        rows.append([float(params[name]) for name in names if name in params])
        targets.append(value)
    if len(rows) < 2 or not rows or len({len(r) for r in rows}) != 1:
        return {}
    model = RandomForestRegressor(n_estimators=50, random_state=int(cfg.random_state))
    model.fit(np.asarray(rows, dtype=float), np.asarray(targets, dtype=float))
    return {name: float(score) for name, score in zip(names, model.feature_importances_, strict=True)}
