"""Run a tiny grouped-protocol smoke test."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    """Run one all_train mode to verify paths, QC, optimisation, and summaries."""

    os.environ.setdefault("MPLBACKEND", "Agg")
    base = Path(__file__).resolve().parent
    sys.path.insert(0, str(base / "src"))

    from ppg_hr.experimental.run_batch_protocol import run_batch_adaptive_protocol

    def progress(info: dict[str, object]) -> None:
        stage = info.get("stage")
        if stage in {"qc", "preprocess", "optimization_mode"}:
            print(f"STAGE {stage} {info}", flush=True)
        elif stage == "optimization":
            print(
                "TRIAL "
                f"{info.get('motion_type')} "
                f"{info.get('target_scope')}/{info.get('cascade_scheme')}/{info.get('adaptive_filter')} "
                f"value={info.get('objective_value')} "
                f"aae={info.get('aae_bpm')} acc={info.get('accuracy_pct')}",
                flush=True,
            )

    result = run_batch_adaptive_protocol(
        input_dir=base / "testdata",
        output_root=base / "outputs",
        run_name="debug_grouped_protocol",
        project_root=base,
        clean_outputs=True,
        data_split_mode="all_train",
        objective_mode="accuracy",
        target_scopes=["motion_only"],
        cascade_schemes=["ACC3"],
        active_adaptive_filters=["lms"],
        cascade_train_budgets={"ACC3": {"n_trials": 1, "n_repeats": 1}},
        max_iterations=1,
        num_repeats=1,
        random_state=42,
        fs_origin=100,
        n_jobs=1,
        debug_mode=True,
        verbose=True,
        progress_callback=progress,
    )

    print("BATCH_SUMMARY", result.batch_summary_csv)
    if result.batch_summary_csv is not None and Path(result.batch_summary_csv).exists():
        print(pd.read_csv(result.batch_summary_csv).to_string(index=False))
    print("FINAL_SUMMARY")
    for key, path in sorted(result.final_summary_tables.items()):
        print(key, path)


if __name__ == "__main__":
    main()
