"""Grouped batch runner for the adaptive PPG heart-rate protocol."""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

try:
    import optuna
    from optuna.samplers import TPESampler
except ModuleNotFoundError:  # pragma: no cover
    optuna = None
    TPESampler = None

from ..params import CascadeScheme, ProtocolParams, TargetScope
from .batch_pairing import SamplePair, discover_sample_pairs_with_unpaired
from .cascade_solver import extract_plain_fft_hr, run_protocol_trial
from .preprocess_protocol import PROTOCOL_CHANNELS, ProtocolDataset, load_and_preprocess_protocol
from .protocol_outputs import write_qc_tables
from .protocol_search_space import (
    ProtocolSearchSpace,
    ProtocolTrialParams,
    active_search_names,
    decode_protocol_search_space,
    default_protocol_search_space,
    options_for_filter,
)
from .qc import QcResult, quality_filter_sample

__all__ = [
    "BatchProtocolResult",
    "build_output_run_name",
    "manual_redraw_best_params",
    "run_batch_adaptive_protocol",
    "safe_clean_run_dir",
]


@dataclass
class BatchProtocolResult:
    """Return payload from :func:`run_batch_adaptive_protocol`."""

    input_dir: Path
    run_dir: Path
    csv_out_dir: Path
    report_out_dir: Path
    fig_out_dir: Path
    good_samples: list[QcResult] = field(default_factory=list)
    bad_samples: list[QcResult] = field(default_factory=list)
    pairs: list[SamplePair] = field(default_factory=list)
    qc_tables: dict[str, Path] = field(default_factory=dict)
    motion_type_tables: dict[str, Path] = field(default_factory=dict)
    final_summary_tables: dict[str, Path] = field(default_factory=dict)
    batch_summary_csv: Path | None = None
    mode_results: dict[str, list[Any]] = field(default_factory=dict)
    sample_outputs: dict[str, Any] = field(default_factory=dict)


def build_output_run_name(
    target_scopes: list[str | TargetScope],
    cascade_schemes: list[str | CascadeScheme],
    adaptive_filters: list[str],
    objective_mode: str,
    data_split_mode: str,
) -> str:
    """Build the isolated output directory name from active mode dimensions."""

    scopes = "-".join(_enum_value(x) for x in target_scopes)
    schemes = "-".join(_enum_value(x) for x in cascade_schemes)
    filters = "-".join(str(x) for x in adaptive_filters)
    return f"{scopes}__{schemes}__{filters}__{objective_mode}__{data_split_mode}"


def safe_clean_run_dir(project_root: str | Path, run_dir: str | Path) -> None:
    """Delete only the current run directory under PROJECT_ROOT/outputs.

    中文注释：清空输出只允许发生在 outputs/<run_name> 内，显式禁止删除
    testdata、src、notebooks 和工程根目录，避免 Notebook 误配置造成数据损坏。
    """

    root = Path(project_root).resolve()
    outputs = (root / "outputs").resolve()
    target = Path(run_dir).resolve()
    protected = {root, root / "testdata", root / "src", root / "notebooks"}
    if target in protected or outputs not in [target, *target.parents]:
        raise ValueError(f"Refuse to clean unsafe output path: {target}")
    if target.exists():
        shutil.rmtree(target)


def run_batch_adaptive_protocol(
    *,
    input_dir: str | Path,
    output_root: str | Path | None = None,
    run_name: str | None = None,
    project_root: str | Path | None = None,
    clean_outputs: bool = False,
    data_split_mode: str = "split",
    val_groups_per_type: int = 1,
    test_groups_per_type: int = 1,
    objective_mode: str = "aae",
    active_adaptive_filters: list[str] | None = None,
    cascade_train_budgets: dict[str, dict[str, int]] | None = None,
    csv_out_dir: str | Path | None = None,
    report_out_dir: str | Path | None = None,
    fig_out_dir: str | Path | None = None,
    max_iterations: int = 350,
    num_repeats: int = 3,
    random_state: int = 42,
    num_seed_points: int = 10,
    fs_origin: int = 100,
    penalty_value: float = 999.0,
    parallel_repeats: int = 1,
    n_jobs: int | None = 1,
    debug_mode: bool = False,
    search_space: ProtocolSearchSpace | None = None,
    target_scopes: list[TargetScope | str] | None = None,
    cascade_schemes: list[CascadeScheme | str] | None = None,
    verbose: bool = True,
    on_log: Callable[[str], None] | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> BatchProtocolResult:
    """Run pair discovery, QC, grouped hyper-parameter search, and summaries.

    中文注释：这里的 train/val/test 不是训练持久模型。每个 trial 只是评估一组
    超参数；自适应滤波权重只在窗口内在线更新，不跨文件保存。
    """

    del parallel_repeats, n_jobs
    input_path = Path(input_dir).resolve()
    root = Path(project_root).resolve() if project_root is not None else input_path.parent.resolve()
    scopes = [_to_scope(x) for x in (target_scopes or [TargetScope.MOTION_ONLY, TargetScope.MOTION_AND_RECOVERY])]
    schemes = [_to_scheme(x) for x in (cascade_schemes or list(CascadeScheme))]
    filters = [str(x) for x in (active_adaptive_filters or ["lms"])]
    if any(f not in {"lms", "volterra", "rff_lms"} for f in filters):
        raise ValueError("adaptive_filter must be one of: lms, volterra, rff_lms")
    if str(objective_mode).lower() not in {"aae", "accuracy"}:
        raise ValueError('objective_mode must be "aae" or "accuracy"')
    if str(data_split_mode).lower() not in {"split", "all_train"}:
        raise ValueError('data_split_mode must be "split" or "all_train"')

    if run_name is None:
        run_name = build_output_run_name(scopes, schemes, filters, str(objective_mode).lower(), str(data_split_mode).lower())
    if output_root is None:
        if csv_out_dir is not None:
            run_dir = Path(csv_out_dir).resolve().parent
        else:
            run_dir = root / "outputs" / run_name
    else:
        run_dir = Path(output_root).resolve() / run_name
    if clean_outputs:
        safe_clean_run_dir(root, run_dir)

    csv_dir = Path(csv_out_dir).resolve() if csv_out_dir is not None else run_dir / "csv"
    report_dir = Path(report_out_dir).resolve() if report_out_dir is not None else run_dir / "report"
    fig_dir = Path(fig_out_dir).resolve() if fig_out_dir is not None else run_dir / "signal_figures"
    final_dir = run_dir / "final_summary"
    for path in (csv_dir, report_dir, fig_dir, final_dir):
        path.mkdir(parents=True, exist_ok=True)

    def _log(message: str) -> None:
        if on_log is not None:
            on_log(message)
        elif verbose:
            print(message)

    def _progress(info: dict[str, Any]) -> None:
        if on_progress is not None:
            on_progress(dict(info))
        if progress_callback is not None:
            progress_callback(dict(info))

    discovery = discover_sample_pairs_with_unpaired(input_path)
    _log(f"配对总数: {len(discovery.pairs)}")
    _log(f"未配对文件数量: {len(discovery.unpaired)}")

    good_qc: list[QcResult] = []
    bad_qc: list[QcResult] = []
    good_pairs: list[SamplePair] = []
    qc_by_stem: dict[str, QcResult] = {}
    for idx, pair in enumerate(discovery.pairs, start=1):
        _progress({"stage": "qc", "current": idx, "total": len(discovery.pairs), "sample": pair.stem})
        qc = quality_filter_sample(
            pair.sensor_csv,
            fs=fs_origin,
            group_id=pair.motion_id,
            motion_type=pair.motion_type,
            ref_csv=pair.ref_csv,
        )
        qc_by_stem[pair.stem] = qc
        if qc.is_good:
            good_qc.append(qc)
            good_pairs.append(pair)
        else:
            bad_qc.append(qc)
    _log(f"好样本数量: {len(good_qc)}")
    _log(f"坏样本数量: {len(bad_qc)}")
    qc_tables = write_qc_tables(csv_dir, good=good_qc, bad=bad_qc, unpaired=discovery.unpaired)

    group_rows = _motion_group_rows(good_pairs)
    motion_table = csv_dir / "motion_type_groups.csv"
    pd.DataFrame(group_rows).to_csv(motion_table, index=False, encoding="utf-8-sig")
    _log(f"当前识别到的运动类型列表: {sorted({p.motion_type for p in good_pairs})}")
    for row in group_rows:
        _log(f"{row['motion_type']}: {row['group_id']} | {row['file_name']}")

    cfg = ProtocolParams(
        fs_origin=fs_origin,
        max_iterations=int(max_iterations),
        num_repeats=int(num_repeats),
        random_state=int(random_state),
        num_seed_points=int(num_seed_points),
        penalty_value=float(penalty_value),
        parallel_repeats=1,
        debug_mode=bool(debug_mode),
        objective_mode=str(objective_mode).lower(),
    )
    space = search_space or default_protocol_search_space()
    batch_rows: list[dict[str, Any]] = []
    final_rows: dict[tuple[str, str], list[dict[str, Any]]] = {
        (scope.value, metric): [] for scope in TargetScope for metric in ("aae", "accuracy")
    }

    for motion_type, pairs in _group_pairs(good_pairs).items():
        split = _split_pairs(pairs, data_split_mode, val_groups_per_type, test_groups_per_type, random_state, motion_type)
        mdir = run_dir / motion_type
        mdir.mkdir(parents=True, exist_ok=True)
        _write_split_files(mdir / "split_files.csv", split)
        _log(f"开始运动类型 {motion_type}: train={len(split['train'])}, val={len(split['val'])}, test={len(split['test'])}")

        datasets = _load_split_datasets(split, fs_origin, fig_dir, _progress)
        mode_summaries: list[dict[str, Any]] = []
        per_group_rows: list[dict[str, Any]] = []
        best_by_filter: dict[str, list[dict[str, Any]]] = {f: [] for f in filters}
        curve_rows: list[dict[str, Any]] = []

        objective_set = "val" if str(data_split_mode).lower() == "split" else "train"
        for scope in scopes:
            for scheme in schemes:
                budget = (cascade_train_budgets or {}).get(scheme.value, {})
                local_cfg = replace(
                    cfg,
                    max_iterations=int(budget.get("n_trials", cfg.max_iterations)),
                    num_repeats=int(budget.get("n_repeats", cfg.num_repeats)),
                )
                for filt in filters:
                    _progress(
                        {
                            "stage": "optimization_mode",
                            "motion_type": motion_type,
                            "target_scope": scope.value,
                            "cascade_scheme": scheme.value,
                            "adaptive_filter": filt,
                        }
                    )
                    opt = _optimise_group_mode(
                        datasets[objective_set],
                        motion_type,
                        scope,
                        scheme,
                        filt,
                        local_cfg,
                        space,
                        on_progress=_progress,
                    )
                    best_params = opt["best_params"]
                    curve_rows.extend(opt["curve_rows"])
                    best_by_filter[filt].append({"motion_type": motion_type, "target_scope": scope.value, "cascade_scheme": scheme.value, **best_params.to_dict()})

                    set_metrics: dict[str, dict[str, float]] = {}
                    for set_name, set_datasets in datasets.items():
                        metrics, group_rows_metrics = _evaluate_group(set_datasets, scope, scheme, filt, best_params)
                        set_metrics[set_name] = metrics
                        for row in group_rows_metrics:
                            per_group_rows.append({"motion_type": motion_type, "set": set_name, **row})

                    summary_row = {
                        "motion_type": motion_type,
                        "target_scope": scope.value,
                        "cascade_scheme": scheme.value,
                        "adaptive_filter": filt,
                        "objective_mode": local_cfg.objective_mode,
                        "objective_value": opt["best_value"],
                        "train_aae_bpm": set_metrics["train"]["aae_bpm"],
                        "train_accuracy_pct": set_metrics["train"]["accuracy_pct"],
                        "val_aae_bpm": set_metrics["val"]["aae_bpm"],
                        "val_accuracy_pct": set_metrics["val"]["accuracy_pct"],
                        "test_aae_bpm": set_metrics["test"]["aae_bpm"],
                        "test_accuracy_pct": set_metrics["test"]["accuracy_pct"],
                        "success": opt["success"],
                        "reason": opt["reason"],
                    }
                    mode_summaries.append(summary_row)
                    final_rows[(scope.value, "aae")].append(summary_row)
                    final_rows[(scope.value, "accuracy")].append(summary_row)
                    batch_rows.append(summary_row)
                    gc.collect()

        _write_motion_outputs(mdir, motion_type, mode_summaries, per_group_rows, best_by_filter, curve_rows, scopes, schemes, filters, objective_mode)

    final_paths = _write_final_summary(final_dir, final_rows)
    batch_summary = run_dir / "batch_summary.csv"
    pd.DataFrame(batch_rows).to_csv(batch_summary, index=False, encoding="utf-8-sig")
    return BatchProtocolResult(
        input_dir=input_path,
        run_dir=run_dir,
        csv_out_dir=csv_dir,
        report_out_dir=report_dir,
        fig_out_dir=fig_dir,
        good_samples=good_qc,
        bad_samples=bad_qc,
        pairs=discovery.pairs,
        qc_tables=qc_tables,
        motion_type_tables={"groups": motion_table},
        final_summary_tables=final_paths,
        batch_summary_csv=batch_summary,
    )


def _optimise_group_mode(
    datasets: list[ProtocolDataset],
    motion_type: str,
    scope: TargetScope,
    scheme: CascadeScheme,
    adaptive_filter: str,
    cfg: ProtocolParams,
    space: ProtocolSearchSpace,
    *,
    on_progress: Callable[[dict[str, Any]], None] | None,
) -> dict[str, Any]:
    search_names = active_search_names(space, adaptive_filter)
    mode_key = f"{motion_type}__{scope.value}__{scheme.value}__{adaptive_filter}"
    best_value = float("inf")
    best_params = _default_params(space, adaptive_filter)
    best_reason = ""
    curve_rows: list[dict[str, Any]] = []

    for repeat_idx in range(int(cfg.num_repeats)):
        if optuna is not None and TPESampler is not None:
            sampler = TPESampler(seed=int(cfg.random_state) + repeat_idx, n_startup_trials=min(int(cfg.num_seed_points), int(cfg.max_iterations)))
            study = optuna.create_study(direction="minimize", sampler=sampler)

            def objective(trial: optuna.trial.Trial) -> float:
                idx_map = {name: trial.suggest_int(name, 0, len(options_for_filter(space, name, adaptive_filter)) - 1) for name in search_names}
                params = decode_protocol_search_space(space, idx_map, adaptive_filter=adaptive_filter, mode_key=mode_key, repeat_idx=repeat_idx, random_state=cfg.random_state)
                return _record_group_trial(datasets, motion_type, scope, scheme, adaptive_filter, cfg, params, repeat_idx, trial.number, curve_rows, on_progress)

            study.optimize(objective, n_trials=int(cfg.max_iterations), show_progress_bar=False)
            if study.best_value < best_value:
                best_value = float(study.best_value)
                best_params = decode_protocol_search_space(
                    space,
                    {name: int(study.best_trial.params[name]) for name in search_names},
                    adaptive_filter=adaptive_filter,
                    mode_key=mode_key,
                    repeat_idx=repeat_idx,
                    random_state=cfg.random_state,
                )
        else:
            rng = np.random.default_rng(int(cfg.random_state) + repeat_idx)
            for trial_idx in range(int(cfg.max_iterations)):
                idx_map = {name: int(rng.integers(0, len(options_for_filter(space, name, adaptive_filter)))) for name in search_names}
                params = decode_protocol_search_space(space, idx_map, adaptive_filter=adaptive_filter, mode_key=mode_key, repeat_idx=repeat_idx, random_state=cfg.random_state)
                value = _record_group_trial(datasets, motion_type, scope, scheme, adaptive_filter, cfg, params, repeat_idx, trial_idx, curve_rows, on_progress)
                if value < best_value:
                    best_value = value
                    best_params = params

    if curve_rows:
        best_row = min(curve_rows, key=lambda r: float(r["objective_value"]))
        best_reason = str(best_row.get("reason", ""))
    return {"best_value": best_value, "best_params": best_params, "curve_rows": curve_rows, "success": np.isfinite(best_value), "reason": best_reason}


def _record_group_trial(
    datasets: list[ProtocolDataset],
    motion_type: str,
    scope: TargetScope,
    scheme: CascadeScheme,
    adaptive_filter: str,
    cfg: ProtocolParams,
    params: ProtocolTrialParams,
    repeat_idx: int,
    trial_idx: int,
    curve_rows: list[dict[str, Any]],
    on_progress: Callable[[dict[str, Any]], None] | None,
) -> float:
    metrics, _ = _evaluate_group(datasets, scope, scheme, adaptive_filter, params)
    value = 100.0 - metrics["accuracy_pct"] if cfg.objective_mode == "accuracy" else metrics["aae_bpm"]
    if not np.isfinite(value):
        value = float(cfg.penalty_value)
    previous = [r["objective_value"] for r in curve_rows if r["motion_type"] == motion_type and r["target_scope"] == scope.value and r["cascade_scheme"] == scheme.value and r["adaptive_filter"] == adaptive_filter and r["repeat_idx"] == repeat_idx]
    best_so_far = min([*previous, value]) if previous else value
    reason = metrics.get("reason", "")
    row = {
        "motion_type": motion_type,
        "target_scope": scope.value,
        "cascade_scheme": scheme.value,
        "adaptive_filter": adaptive_filter,
        "repeat_idx": int(repeat_idx),
        "trial_idx": int(trial_idx),
        "objective_value": float(value),
        "aae_bpm": float(metrics["aae_bpm"]),
        "accuracy_pct": float(metrics["accuracy_pct"]),
        "best_so_far": float(best_so_far),
        "success": bool(metrics["success"]),
        "reason": reason,
    }
    curve_rows.append(row)
    if on_progress is not None:
        on_progress({"stage": "optimization", **row, "objective_mode": cfg.objective_mode})
    return float(value)


def _evaluate_group(
    datasets: list[ProtocolDataset],
    scope: TargetScope,
    scheme: CascadeScheme,
    adaptive_filter: str,
    params: ProtocolTrialParams,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    errs: list[float] = []
    acc_hits = 0
    acc_total = 0
    rows: list[dict[str, Any]] = []
    reasons: list[str] = []
    for ds in datasets:
        run = run_protocol_trial(ds, scheme, scope, params, adaptive_filter=adaptive_filter)
        if run.success and not run.frame.empty:
            e = run.frame.loc[run.frame["is_filtered_segment"].astype(bool), "adaptive_abs_err_bpm"].to_numpy(dtype=float)
            e = e[np.isfinite(e)]
            errs.extend(e.tolist())
            acc_hits += int(np.sum(e <= 5.0))
            acc_total += int(e.size)
        else:
            reasons.append(f"{ds.sample_stem}: {run.reason}")
        rows.append(
            {
                "group_id": ds.sample_stem.removeprefix("multi_"),
                "target_scope": scope.value,
                "cascade_scheme": scheme.value,
                "adaptive_filter": adaptive_filter,
                "aae_bpm": float(run.adaptive_aae_bpm),
                "accuracy_pct": float(run.adaptive_acc_pct),
                "success": bool(run.success),
                "reason": run.reason,
            }
        )
    aae = float(np.mean(errs)) if errs else float("nan")
    accuracy = float(acc_hits / acc_total * 100.0) if acc_total else float("nan")
    return {"aae_bpm": aae, "accuracy_pct": accuracy, "success": bool(errs), "reason": "; ".join(reasons[:3])}, rows


def manual_redraw_best_params(
    *,
    sensor_csv_path: str | Path,
    ref_csv_path: str | Path,
    target_scope: str | TargetScope,
    cascade_scheme: str | CascadeScheme,
    adaptive_filter: str,
    best_param_csv_path: str | Path,
    output_dir: str | Path,
    fs_origin: int = 100,
) -> dict[str, Path]:
    """Rerun one sample with best params and draw HR curves manually.

    中文注释：主训练流程不画 HR 对比图；如需检查某个最佳参数组合，用本函数
    重新跑单个原始样本，输出训练段 HR 图和全局 HR 图。
    """

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    params = _params_from_csv(best_param_csv_path, target_scope, cascade_scheme, adaptive_filter)
    ds = load_and_preprocess_protocol(sensor_csv_path, ref_csv_path, fs_origin=fs_origin)
    run = run_protocol_trial(ds, _to_scheme(cascade_scheme), _to_scope(target_scope), params, adaptive_filter=adaptive_filter)
    train_png = out / f"manual_train_hr_{ds.sample_stem}_{_enum_value(target_scope)}_{_enum_value(cascade_scheme)}_{adaptive_filter}.png"
    global_png = out / f"manual_global_hr_{ds.sample_stem}_{_enum_value(target_scope)}_{_enum_value(cascade_scheme)}_{adaptive_filter}.png"
    _plot_manual_hr(run.frame, train_png, global_png, params, ds.fs)
    return {"train_hr": train_png, "global_hr": global_png}


def _plot_manual_hr(frame: pd.DataFrame, train_png: Path, global_png: Path, params: ProtocolTrialParams, fs: int) -> None:
    plt = _prepare_matplotlib(train_png)
    if frame.empty:
        frame = pd.DataFrame(columns=["time_s", "ref_hr_bpm", "baseline_ppg_hr_bpm", "adaptive_hr_bpm", "is_filtered_segment", "adaptive_abs_err_bpm"])
    train = frame.loc[frame.get("is_filtered_segment", pd.Series(False, index=frame.index)).astype(bool)].copy()
    _single_hr_plot(plt, train, train_png, "训练段心率曲线", global_fill=False)
    global_frame = frame.copy()
    if not global_frame.empty and "is_filtered_segment" in global_frame:
        mask = ~global_frame["is_filtered_segment"].astype(bool)
        global_frame.loc[mask, "adaptive_hr_bpm"] = global_frame.loc[mask, "baseline_ppg_hr_bpm"]
    _single_hr_plot(plt, global_frame, global_png, "全局心率曲线", global_fill=True)


def _single_hr_plot(plt: Any, frame: pd.DataFrame, out_path: Path, title: str, *, global_fill: bool) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    if not frame.empty:
        x = frame["time_s"].to_numpy(dtype=float)
        err = np.abs(frame["adaptive_hr_bpm"].to_numpy(dtype=float) - frame["ref_hr_bpm"].to_numpy(dtype=float))
        aae = float(np.nanmean(err))
        acc = float(np.nanmean(err <= 5.0) * 100.0)
        ax.plot(x, frame["ref_hr_bpm"], color="black", linewidth=1.6, label="训练段真实 HR" if not global_fill else "全局真实 HR")
        ax.plot(x, frame["baseline_ppg_hr_bpm"], color="0.55", linestyle="--", linewidth=1.2, label="未去伪影 PPG baseline")
        ax.plot(x, frame["adaptive_hr_bpm"], color="#1f77b4", linewidth=1.4, label=f"adaptive HR AAE={aae:.2f}, accuracy={acc:.1f}%")
    ax.set_title(title)
    ax.set_xlabel("time/s")
    ax.set_ylabel("HR/bpm")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _load_split_datasets(split: dict[str, list[SamplePair]], fs_origin: int, fig_dir: Path, progress: Callable[[dict[str, Any]], None]) -> dict[str, list[ProtocolDataset]]:
    cache: dict[str, ProtocolDataset] = {}
    out: dict[str, list[ProtocolDataset]] = {}
    for set_name, pairs in split.items():
        out[set_name] = []
        for pair in pairs:
            if pair.stem not in cache:
                ds = load_and_preprocess_protocol(pair.sensor_csv, pair.ref_csv, fs_origin=fs_origin)
                cache[pair.stem] = ds
                _plot_signal_figures(pair, ds, fig_dir)
                progress({"stage": "preprocess", "sample": pair.stem, "motion_type": pair.motion_type})
            out[set_name].append(cache[pair.stem])
    return out


def _plot_signal_figures(pair: SamplePair, ds: ProtocolDataset, fig_dir: Path) -> None:
    raw_png = fig_dir / f"raw_clean_13ch_{pair.motion_id}_{pair.motion_type}.png"
    motion_png = fig_dir / f"motion_bandpass_13ch_{pair.motion_id}_{pair.motion_type}.png"
    _plot_13ch(ds, raw_png, title=f"{pair.motion_id} {pair.motion_type} full cleaned 13ch", mask=None)
    mask = np.ones_like(ds.time_s, dtype=bool)
    try:
        from .segmentation import detect_activity_segments

        seg = detect_activity_segments(ds.accx, ds.accy, ds.accz, ds.fs, 8)
        if seg.is_valid:
            mask = (ds.time_s >= seg.motion_start_s) & (ds.time_s <= seg.motion_end_s)
    except Exception:
        pass
    _plot_13ch(ds, motion_png, title=f"{pair.motion_id} {pair.motion_type} motion bandpass 13ch", mask=mask)


def _plot_13ch(ds: ProtocolDataset, out_path: Path, *, title: str, mask: np.ndarray | None) -> None:
    plt = _prepare_matplotlib(out_path)
    m = np.asarray(mask if mask is not None else np.ones_like(ds.time_s, dtype=bool), dtype=bool)
    if m.sum() < 2:
        m = np.ones_like(ds.time_s, dtype=bool)
    x = ds.time_s[m]
    groups = [
        ("HF", "mV", [("hf1", ds.hf1), ("hf2", ds.hf2)]),
        ("CF", "ratio", [("cf1", ds.cf1), ("cf2", ds.cf2)]),
        ("PPG", "a.u.", [("green", ds.ppg_green), ("red", ds.ppg_red), ("ir", ds.ppg_ir)]),
        ("ACC", "g", [("accx", ds.accx), ("accy", ds.accy), ("accz", ds.accz)]),
        ("Gyro", "dps", [("gyrox", ds.gyrox), ("gyroy", ds.gyroy), ("gyroz", ds.gyroz)]),
    ]
    fig, axes = plt.subplots(5, 1, figsize=(13, 12), sharex=True)
    for ax, (subtitle, ylabel, series) in zip(axes, groups, strict=True):
        for label, values in series:
            ax.plot(x, np.asarray(values, dtype=float)[m], linewidth=1.0, label=label)
        ax.set_title(subtitle)
        ax.set_xlabel("time/s")
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.25)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_motion_outputs(
    mdir: Path,
    motion_type: str,
    summaries: list[dict[str, Any]],
    per_group_rows: list[dict[str, Any]],
    best_by_filter: dict[str, list[dict[str, Any]]],
    curve_rows: list[dict[str, Any]],
    scopes: list[TargetScope],
    schemes: list[CascadeScheme],
    filters: list[str],
    objective_mode: str,
) -> None:
    summary_df = pd.DataFrame(summaries)
    per_group_df = pd.DataFrame(per_group_rows)
    summary_df.to_csv(mdir / "mode_summary_aae.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(mdir / "mode_summary_accuracy.csv", index=False, encoding="utf-8-sig")
    per_group_df.to_csv(mdir / "per_group_aae.csv", index=False, encoding="utf-8-sig")
    per_group_df.to_csv(mdir / "per_group_accuracy.csv", index=False, encoding="utf-8-sig")
    for filt, rows in best_by_filter.items():
        pd.DataFrame(rows).to_csv(mdir / f"best_params_{filt}.csv", index=False, encoding="utf-8-sig")
    with (mdir / "best_params_all.json").open("w", encoding="utf-8") as f:
        json.dump(_jsonify(best_by_filter), f, ensure_ascii=False, indent=2)
    curve_df = pd.DataFrame(curve_rows, columns=["motion_type", "target_scope", "cascade_scheme", "adaptive_filter", "repeat_idx", "trial_idx", "objective_value", "aae_bpm", "accuracy_pct", "best_so_far", "success", "reason"])
    curve_df.to_csv(mdir / "bayes_curve_data.csv", index=False, encoding="utf-8-sig")
    _plot_bayes_curve(curve_df, mdir / "bayes_curve.png", motion_type, scopes, schemes, filters, objective_mode)


def _plot_bayes_curve(df: pd.DataFrame, out_path: Path, motion_type: str, scopes: list[TargetScope], schemes: list[CascadeScheme], filters: list[str], objective_mode: str) -> None:
    plt = _prepare_matplotlib(out_path)
    combos = [(s, c, f) for s in scopes for c in schemes for f in filters]
    n = max(1, len(combos))
    cols = min(3, n)
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.2 * rows), squeeze=False)
    for ax, (scope, scheme, filt) in zip(axes.ravel(), combos, strict=False):
        sub = df[(df["target_scope"] == scope.value) & (df["cascade_scheme"] == scheme.value) & (df["adaptive_filter"] == filt)]
        ax.set_title(f"{scope.value} / {scheme.value} / {filt}")
        ax.set_xlabel("trial index")
        ax.set_ylabel("objective value")
        ax.grid(True, alpha=0.25)
        if sub.empty:
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center")
            continue
        x = sub["trial_idx"].to_numpy(dtype=float)
        y = sub["objective_value"].to_numpy(dtype=float)
        ax.plot(x, y, marker="o", linewidth=1.0, label=objective_mode)
        ax.plot(x, sub["best_so_far"].to_numpy(dtype=float), linewidth=1.4, label="best")
        best = sub.loc[sub["objective_value"].idxmin()]
        ax.legend(title=f"best AAE={best['aae_bpm']:.2f}, acc={best['accuracy_pct']:.1f}%")
    for ax in axes.ravel()[len(combos) :]:
        ax.axis("off")
    fig.suptitle(f"{motion_type} bayes curve")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_final_summary(final_dir: Path, final_rows: dict[tuple[str, str], list[dict[str, Any]]]) -> dict[str, Path]:
    columns = ["motion_type", "target_scope", "cascade_scheme", "adaptive_filter", "test_aae_bpm", "test_accuracy_pct", "train_aae_bpm", "val_aae_bpm", "success", "reason"]
    paths: dict[str, Path] = {}
    for scope in [TargetScope.MOTION_ONLY, TargetScope.MOTION_AND_RECOVERY, TargetScope.MOTION_POST10]:
        for metric in ("aae", "accuracy"):
            path = final_dir / f"{scope.value}_test_{metric}.csv"
            rows = final_rows.get((scope.value, metric), [])
            pd.DataFrame(rows, columns=columns).to_csv(path, index=False, encoding="utf-8-sig")
            paths[f"{scope.value}_{metric}"] = path
    return paths


def _split_pairs(pairs: list[SamplePair], mode: str, val_n: int, test_n: int, random_state: int, motion_type: str) -> dict[str, list[SamplePair]]:
    ordered = sorted(pairs, key=lambda p: p.motion_index)
    if str(mode).lower() == "all_train":
        return {"train": ordered, "val": ordered, "test": ordered}
    if len(ordered) - int(val_n) - int(test_n) < 1:
        raise ValueError(f"运动类型 {motion_type} 好样本数量不足，无法按 m={val_n}, k={test_n} 划分 train/val/test。")
    rng = np.random.default_rng(int(random_state))
    shuffled = list(ordered)
    rng.shuffle(shuffled)
    test = shuffled[: int(test_n)]
    val = shuffled[int(test_n) : int(test_n) + int(val_n)]
    train = shuffled[int(test_n) + int(val_n) :]
    return {"train": train, "val": val, "test": test}


def _write_split_files(path: Path, split: dict[str, list[SamplePair]]) -> None:
    rows = []
    for set_name, pairs in split.items():
        rows.extend({"set": set_name, "group_id": p.motion_id, "motion_type": p.motion_type, "file_name": p.sensor_csv.name, "ref_file": p.ref_csv.name} for p in pairs)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def _params_from_csv(path: str | Path, target_scope: str | TargetScope, cascade_scheme: str | CascadeScheme, adaptive_filter: str) -> ProtocolTrialParams:
    df = pd.read_csv(path)
    if "target_scope" in df.columns:
        df = df[df["target_scope"].astype(str) == _enum_value(target_scope)]
    if "cascade_scheme" in df.columns:
        df = df[df["cascade_scheme"].astype(str) == _enum_value(cascade_scheme)]
    if "adaptive_filter" in df.columns:
        df = df[df["adaptive_filter"].astype(str) == str(adaptive_filter)]
    if df.empty:
        raise ValueError("No matching best-parameter row found")
    row = df.iloc[0].to_dict()
    fields = ProtocolTrialParams().__dataclass_fields__.keys()
    values = {k: row[k] for k in fields if k in row and pd.notna(row[k])}
    values["adaptive_filter"] = adaptive_filter
    return ProtocolTrialParams(**values)


def _group_pairs(pairs: list[SamplePair]) -> dict[str, list[SamplePair]]:
    out: dict[str, list[SamplePair]] = {}
    for pair in pairs:
        out.setdefault(pair.motion_type, []).append(pair)
    return dict(sorted(out.items()))


def _motion_group_rows(pairs: list[SamplePair]) -> list[dict[str, Any]]:
    return [{"motion_type": p.motion_type, "motion_index": p.motion_index, "group_id": p.motion_id, "file_name": p.sensor_csv.name, "ref_file": p.ref_csv.name} for p in sorted(pairs, key=lambda x: (x.motion_type, x.motion_index))]


def _default_params(space: ProtocolSearchSpace, adaptive_filter: str) -> ProtocolTrialParams:
    values = {name: options_for_filter(space, name, adaptive_filter)[0] for name in active_search_names(space, adaptive_filter)}
    values["adaptive_filter"] = adaptive_filter
    return ProtocolTrialParams(**values)


def _to_scope(value: TargetScope | str) -> TargetScope:
    return value if isinstance(value, TargetScope) else TargetScope(str(value))


def _to_scheme(value: CascadeScheme | str) -> CascadeScheme:
    return value if isinstance(value, CascadeScheme) else CascadeScheme(str(value))


def _enum_value(value: Any) -> str:
    return value.value if hasattr(value, "value") else str(value)


def _prepare_matplotlib(out_path: Path) -> Any:
    mpl_cache = out_path.parent / ".matplotlib"
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _jsonify(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj
