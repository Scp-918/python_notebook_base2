"""Search-space helpers for the batch adaptive protocol.

中文说明：
Optuna 采样的是每个超参数候选列表中的“整数索引”，本模块负责把索引
解码成真实协议参数。这样可以保持搜索空间离散、可复现，也方便 JSON 保存。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any

import numpy as np

from ..params import ProtocolSearchParams

__all__ = [
    "ProtocolSearchSpace",
    "ProtocolTrialParams",
    "active_search_names",
    "decode_protocol_search_space",
    "default_protocol_search_space",
    "options_for_filter",
    "stable_seed",
]

ProtocolSearchSpace = ProtocolSearchParams


@dataclass(frozen=True)
class ProtocolTrialParams:
    """Concrete parameter values for one protocol trial."""

    Fs_Target: int = 100
    TW: int = 8
    Kstop: float = 0.3
    max_order: int = 16
    M_base: int = 2
    C_scale: float = 1.4
    K_max: int = 12
    Spec_Penalty_Width: float = 0.2
    Spec_Penalty_Weight: float = 0.2
    smooth_win_len: int = 7
    hr_range_hz: float = 25.0 / 60.0
    slew_limit_bpm: int = 10
    slew_step_bpm: int = 7
    LMS_Mu_Base: float = 0.01
    LMS_Mu_Min: float = 1e-6
    adaptive_filter: str = "lms"
    alpha_u: float = 0.05
    M2: int = 3
    rff_D: int = 100
    rff_sigma: float = 1.0
    rff_seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return parameter values as plain Python scalars."""

        return asdict(self)


def default_protocol_search_space() -> ProtocolSearchSpace:
    """Return the protocol grid requested by the experiment specification."""

    return ProtocolSearchParams()


def decode_protocol_search_space(
    space: ProtocolSearchSpace,
    idx_map: dict[str, int],
    *,
    adaptive_filter: str = "lms",
    mode_key: str = "",
    repeat_idx: int = 0,
    random_state: int = 42,
) -> ProtocolTrialParams:
    """Decode integer option indices to :class:`ProtocolTrialParams`."""

    values: dict[str, Any] = {}
    active_names = active_search_names(space, adaptive_filter)
    for name in active_names:
        # 中文注释：逐个参数把整数候选索引映射回真实数值。
        options = options_for_filter(space, name, adaptive_filter)
        idx = int(idx_map[name])
        if not 0 <= idx < len(options):
            raise IndexError(f"Index {idx} out of range for {name}")
        value = options[idx]
        if isinstance(value, np.integer | np.floating):
            value = value.item()
        values[name] = value
    values["adaptive_filter"] = str(adaptive_filter)
    if adaptive_filter == "rff_lms":
        seed_payload = {
            "params": values,
            "mode_key": mode_key,
            "repeat_idx": int(repeat_idx),
            "random_state": int(random_state),
        }
        values["rff_seed"] = stable_seed(seed_payload)
    return ProtocolTrialParams(**values)


def active_search_names(space: ProtocolSearchSpace, adaptive_filter: str) -> list[str]:
    """Return search dimensions used by one adaptive filter.

    中文注释：公共参数所有滤波器共享；LMS/Volterra/RFF-LMS 只暴露各自真正
    使用的专属参数，避免 Optuna 在无效维度上采样。
    """

    common = [
        "Fs_Target",
        "TW",
        "Kstop",
        "max_order",
        "M_base",
        "C_scale",
        "K_max",
        "Spec_Penalty_Width",
        "Spec_Penalty_Weight",
        "smooth_win_len",
        "hr_range_hz",
        "slew_limit_bpm",
        "slew_step_bpm",
    ]
    filt = str(adaptive_filter)
    if filt == "rff_lms":
        names = common + ["LMS_Mu_Base", "rff_D", "rff_sigma"]
    elif filt == "volterra":
        names = common + ["LMS_Mu_Base", "alpha_u", "M2"]
    else:
        names = common + ["LMS_Mu_Base"]
    return [name for name in names if hasattr(space, name)]


def options_for_filter(space: ProtocolSearchSpace, name: str, adaptive_filter: str) -> list[Any]:
    """Return candidate options, including filter-specific overrides."""

    if str(adaptive_filter) == "rff_lms" and name == "LMS_Mu_Base":
        return [0.006, 0.008, 0.01]
    return space.options(name)


def stable_seed(payload: Any) -> int:
    """Create a deterministic uint32 seed from JSON-serialisable content."""

    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % (2**32)
