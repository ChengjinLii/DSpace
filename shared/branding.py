"""Canonical product identity and backwards-compatible environment variable mirroring."""

import os
from pathlib import Path

PRODUCT_NAME = "DSpace"
LEGACY_NAMES = ("SlicerDSpace", "SlicerDDSurfer")
LEGACY_NAME = LEGACY_NAMES[0]
ENV_PREFIX = "DSPACE_"
LEGACY_ENV_PREFIXES = ("SLICERDSPACE_", "SLICERDDSURFER_")
LEGACY_ENV_PREFIX = LEGACY_ENV_PREFIXES[0]


def mirror_environment(environ=None):
    """Prefer ``DSPACE_*`` while staying compatible with ``SLICERDSPACE_*`` / ``SLICERDDSURFER_*``."""
    env = os.environ if environ is None else environ
    # Propagate canonical DSPACE_* to legacy aliases used by downstream worker scripts
    for key, value in list(env.items()):
        if key.startswith(ENV_PREFIX):
            suffix = key[len(ENV_PREFIX):]
            for legacy in LEGACY_ENV_PREFIXES:
                env.setdefault(legacy + suffix, value)
    # Propagate SLICERDSPACE_* -> DSPACE_* and SLICERDDSURFER_*
    for legacy in LEGACY_ENV_PREFIXES:
        for key, value in list(env.items()):
            if key.startswith(legacy):
                suffix = key[len(legacy):]
                env.setdefault(ENV_PREFIX + suffix, value)
                for other in LEGACY_ENV_PREFIXES:
                    if other != legacy:
                        env.setdefault(other + suffix, value)


def reuse_legacy_path(path):
    """Reuse an existing user directory without moving or redownloading assets."""
    path = Path(path)
    if path.exists():
        return path
    for current_name in (PRODUCT_NAME, *LEGACY_NAMES):
        if current_name in path.parts:
            idx = path.parts.index(current_name)
            for alt in (PRODUCT_NAME, *LEGACY_NAMES):
                if alt == current_name:
                    continue
                parts = list(path.parts)
                parts[idx] = alt
                candidate = Path(*parts)
                if candidate.exists():
                    return candidate
            break
    return path
