"""Validated pure-Python parameter schemas for tractography and microstructure algorithms.

Empty/default JSON ``"{}"`` produces 100% backward-compatible backend configs and CLI arguments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Any, Mapping, Optional


def _load_json_mapping(raw: Mapping[str, Any] | str | None, label: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid {label} parameters JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{label} parameters must be a JSON object.")
        return dict(parsed)
    if isinstance(raw, Mapping):
        return dict(raw)
    raise ValueError(f"{label} parameters must be a mapping or JSON string.")


def _check_known_keys(data: Mapping[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown {label} parameter(s): {', '.join(unknown)}")


def _require_int(value: Any, name: str, minimum: int, maximum: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} {name} must be an integer.")
    if not (minimum <= value <= maximum):
        raise ValueError(f"{label} {name} must be between {minimum} and {maximum}; got {value}.")
    return int(value)


def _require_optional_pos_int(value: Any, name: str, maximum: int, label: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} {name} must be an integer or None.")
    if value == 0:
        return None
    if not (1 <= value <= maximum):
        raise ValueError(f"{label} {name} must be 0 (unseeded) or between 1 and {maximum}; got {value}.")
    return int(value)


def _require_float(value: Any, name: str, minimum: float, maximum: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} {name} must be a number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} {name} must be finite.")
    if not (minimum <= number <= maximum):
        raise ValueError(f"{label} {name} must be between {minimum:g} and {maximum:g}; got {number:g}.")
    return number


def _require_optional_pos_float(value: Any, name: str, maximum: float, label: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} {name} must be a number or None.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} {name} must be finite.")
    if number == 0.0:
        return None
    if not (0.0 < number <= maximum):
        raise ValueError(f"{label} {name} must be 0 (auto) or between 0 and {maximum:g}; got {number:g}.")
    return number


def _require_bool(value: Any, name: str, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} {name} must be a boolean.")
    return value


def _minimal_overrides_json(current: Mapping[str, Any], defaults: Mapping[str, Any]) -> str:
    diff = {key: value for key, value in current.items() if value != defaults[key]}
    return json.dumps(diff, sort_keys=True) if diff else "{}"


# ---------------------------------------------------------------------------
# 1. CSD / ACT tractography parameters
# ---------------------------------------------------------------------------

CSD_ACT_ALGORITHMS = ("iFOD2", "SD_Stream")
CSD_ACT_SEEDING_MODES = ("dynamic", "gmwmi")
CSD_ACT_KEYS = frozenset({
    "select_streamlines",
    "algorithm",
    "seeding",
    "min_length_mm",
    "max_length_mm",
    "step_size_mm",
    "cutoff",
    "use_sift2",
    "random_seed",
})


@dataclass(frozen=True)
class CSDActParameters:
    select_streamlines: int = 1_000_000
    algorithm: str = "iFOD2"
    seeding: str = "dynamic"
    min_length_mm: float = 10.0
    max_length_mm: float = 250.0
    step_size_mm: Optional[float] = None
    cutoff: Optional[float] = None
    use_sift2: bool = True
    random_seed: Optional[int] = None


CSD_ACT_DEFAULTS = asdict(CSDActParameters())


def _normalize_csd_act_entry(key: str, value: Any) -> Any:
    if key == "select_streamlines":
        return _require_int(value, key, 1000, 10_000_000, "CSD/ACT")
    if key == "algorithm":
        if not isinstance(value, str) or value not in CSD_ACT_ALGORITHMS:
            raise ValueError(f"CSD/ACT algorithm must be one of {', '.join(CSD_ACT_ALGORITHMS)}; got {value!r}.")
        return value
    if key == "seeding":
        if not isinstance(value, str) or value not in CSD_ACT_SEEDING_MODES:
            raise ValueError(f"CSD/ACT seeding must be one of {', '.join(CSD_ACT_SEEDING_MODES)}; got {value!r}.")
        return value
    if key == "min_length_mm":
        return _require_float(value, key, 1.0, 100.0, "CSD/ACT")
    if key == "max_length_mm":
        return _require_float(value, key, 10.0, 500.0, "CSD/ACT")
    if key == "step_size_mm":
        return _require_optional_pos_float(value, key, 5.0, "CSD/ACT")
    if key == "cutoff":
        return _require_optional_pos_float(value, key, 1.0, "CSD/ACT")
    if key == "use_sift2":
        return _require_bool(value, key, "CSD/ACT")
    if key == "random_seed":
        return _require_optional_pos_int(value, key, 2_147_483_647, "CSD/ACT")
    raise ValueError(f"Unknown CSD/ACT parameter: {key}")


def parse_csd_act_overrides(raw: Mapping[str, Any] | str | None = None) -> dict[str, Any]:
    """Validate and return only explicitly provided CSD/ACT override keys."""

    data = _load_json_mapping(raw, "CSD/ACT")
    _check_known_keys(data, set(CSD_ACT_KEYS), "CSD/ACT")
    overrides = {key: _normalize_csd_act_entry(key, value) for key, value in data.items()}
    effective = {**CSD_ACT_DEFAULTS, **overrides}
    if effective["min_length_mm"] >= effective["max_length_mm"]:
        raise ValueError(
            f"CSD/ACT requires min_length_mm ({effective['min_length_mm']:g}) "
            f"< max_length_mm ({effective['max_length_mm']:g})."
        )
    return overrides


def validate_csd_act_parameters(raw: Mapping[str, Any] | str | None = None) -> CSDActParameters:
    """Validate overrides and return a complete ``CSDActParameters`` instance."""

    overrides = parse_csd_act_overrides(raw)
    return CSDActParameters(**{**CSD_ACT_DEFAULTS, **overrides})


def csd_act_overrides_json(params: CSDActParameters) -> str:
    return _minimal_overrides_json(asdict(params), CSD_ACT_DEFAULTS)


# ---------------------------------------------------------------------------
# 2. DTI deterministic tractography parameters
# ---------------------------------------------------------------------------

DTI_FIT_METHODS = ("wls", "ols")
DTI_KEYS = frozenset({
    "fit_method",
    "step_size_mm",
    "max_angle_deg",
    "seed_density",
    "min_fa",
    "min_length_mm",
    "max_length_mm",
    "random_seed",
})


@dataclass(frozen=True)
class DTIParameters:
    fit_method: str = "wls"
    step_size_mm: float = 0.5
    max_angle_deg: float = 30.0
    seed_density: int = 1
    min_fa: float = 0.2
    min_length_mm: float = 10.0
    max_length_mm: float = 250.0
    random_seed: int = 12345


DTI_DEFAULTS = asdict(DTIParameters())


def dti_backend_fit_method(fit_method: str) -> str:
    """Map JSON DTI fit method ('wls', 'ols', 'ls') to ``DTITrackingConfig.fit_method`` ('wls' or 'ls')."""

    normalized = str(fit_method or "wls").strip().lower()
    if normalized == "wls":
        return "wls"
    if normalized in {"ols", "ls"}:
        return "ls"
    raise ValueError(f"DTI fit_method must be 'wls' or 'ols'; got {fit_method!r}.")


def _normalize_dti_entry(key: str, value: Any) -> Any:
    if key == "fit_method":
        if not isinstance(value, str):
            raise ValueError(f"DTI fit_method must be 'wls' or 'ols'; got {value!r}.")
        lowered = value.strip().lower()
        if lowered == "wls":
            return "wls"
        if lowered in {"ols", "ls"}:
            return "ols"
        raise ValueError(f"DTI fit_method must be 'wls' or 'ols'; got {value!r}.")
    if key == "step_size_mm":
        return _require_float(value, key, 0.1, 5.0, "DTI")
    if key == "max_angle_deg":
        return _require_float(value, key, 5.0, 90.0, "DTI")
    if key == "seed_density":
        return _require_int(value, key, 1, 5, "DTI")
    if key == "min_fa":
        return _require_float(value, key, 0.01, 0.95, "DTI")
    if key == "min_length_mm":
        return _require_float(value, key, 1.0, 100.0, "DTI")
    if key == "max_length_mm":
        return _require_float(value, key, 10.0, 500.0, "DTI")
    if key == "random_seed":
        return _require_int(value, key, 0, 2_147_483_647, "DTI")
    raise ValueError(f"Unknown DTI parameter: {key}")


def parse_dti_overrides(raw: Mapping[str, Any] | str | None = None) -> dict[str, Any]:
    """Validate and return only explicitly provided DTI tracking override keys."""

    data = _load_json_mapping(raw, "DTI")
    _check_known_keys(data, set(DTI_KEYS), "DTI")
    overrides = {key: _normalize_dti_entry(key, value) for key, value in data.items()}
    effective = {**DTI_DEFAULTS, **overrides}
    if effective["min_length_mm"] >= effective["max_length_mm"]:
        raise ValueError(
            f"DTI requires min_length_mm ({effective['min_length_mm']:g}) "
            f"< max_length_mm ({effective['max_length_mm']:g})."
        )
    return overrides


def validate_dti_parameters(raw: Mapping[str, Any] | str | None = None) -> DTIParameters:
    overrides = parse_dti_overrides(raw)
    return DTIParameters(**{**DTI_DEFAULTS, **overrides})


def dti_overrides_json(params: DTIParameters) -> str:
    return _minimal_overrides_json(asdict(params), DTI_DEFAULTS)


# ---------------------------------------------------------------------------
# 3. SAF short association fibre parameters
# ---------------------------------------------------------------------------

SAF_KEYS = frozenset({
    "select_streamlines",
    "maxlen",
    "notrunc",
    "fast_intersection",
    "gwg_hard",
    "pialfilter",
    "random_seed",
})


@dataclass(frozen=True)
class SAFParameters:
    select_streamlines: int = 1_000_000
    maxlen: float = 90.0
    notrunc: bool = False
    fast_intersection: bool = True
    gwg_hard: bool = False
    pialfilter: bool = False
    random_seed: int = 12345


SAF_DEFAULTS = asdict(SAFParameters())


def _normalize_saf_entry(key: str, value: Any) -> Any:
    if key == "select_streamlines":
        return _require_int(value, key, 1000, 10_000_000, "SAF")
    if key == "maxlen":
        return _require_float(value, key, 10.0, 300.0, "SAF")
    if key in {"notrunc", "fast_intersection", "gwg_hard", "pialfilter"}:
        return _require_bool(value, key, "SAF")
    if key == "random_seed":
        return _require_int(value, key, 0, 2_147_483_647, "SAF")
    raise ValueError(f"Unknown SAF parameter: {key}")


def parse_saf_overrides(raw: Mapping[str, Any] | str | None = None) -> dict[str, Any]:
    """Validate and return only explicitly provided SAF override keys."""

    data = _load_json_mapping(raw, "SAF")
    _check_known_keys(data, set(SAF_KEYS), "SAF")
    return {key: _normalize_saf_entry(key, value) for key, value in data.items()}


def validate_saf_parameters(raw: Mapping[str, Any] | str | None = None) -> SAFParameters:
    overrides = parse_saf_overrides(raw)
    return SAFParameters(**{**SAF_DEFAULTS, **overrides})


def saf_overrides_json(params: SAFParameters) -> str:
    return _minimal_overrides_json(asdict(params), SAF_DEFAULTS)


# ---------------------------------------------------------------------------
# 4. Non-tractography algorithm parameters
# ---------------------------------------------------------------------------

def validate_microstructure_dti_fit_method(value: Any) -> str:
    """Validate microstructure DTI tensor fit method ('wls' or 'ls'; accepts 'ols' alias)."""

    if not isinstance(value, str):
        raise ValueError(f"Microstructure DTI fit_method must be 'wls' or 'ls'; got {value!r}.")
    lowered = value.strip().lower()
    if lowered == "wls":
        return "wls"
    if lowered in {"ls", "ols"}:
        return "ls"
    raise ValueError(f"Microstructure DTI fit_method must be 'wls' or 'ls'; got {value!r}.")


FREEWATER_DEFAULTS = {"max_fraction_for_tissue": 0.7}


def parse_freewater_overrides(raw: Mapping[str, Any] | str | None = None) -> dict[str, Any]:
    data = _load_json_mapping(raw, "Free Water")
    _check_known_keys(data, set(FREEWATER_DEFAULTS), "Free Water")
    overrides: dict[str, Any] = {}
    if "max_fraction_for_tissue" in data:
        overrides["max_fraction_for_tissue"] = _require_float(
            data["max_fraction_for_tissue"], "max_fraction_for_tissue", 0.05, 0.99, "Free Water",
        )
    return overrides


IFW_T2_DEFAULTS = {"t2_gm_ms": 95.0, "t2_csf_ms": 1500.0}


def parse_ifw_overrides(raw: Mapping[str, Any] | str | None = None) -> dict[str, Any]:
    data = _load_json_mapping(raw, "iFW")
    _check_known_keys(data, set(IFW_T2_DEFAULTS), "iFW")
    overrides: dict[str, Any] = {}
    for key in ("t2_gm_ms", "t2_csf_ms"):
        if key in data:
            overrides[key] = _require_float(data[key], key, 1.0, 5000.0, "iFW")
    return overrides


TRACTCLOUD_DEFAULTS = {"batch_size": 2048}


def parse_tractcloud_overrides(raw: Mapping[str, Any] | str | None = None) -> dict[str, Any]:
    data = _load_json_mapping(raw, "TractCloud")
    _check_known_keys(data, set(TRACTCLOUD_DEFAULTS), "TractCloud")
    overrides: dict[str, Any] = {}
    if "batch_size" in data:
        overrides["batch_size"] = _require_int(data["batch_size"], "batch_size", 64, 16384, "TractCloud")
    return overrides
