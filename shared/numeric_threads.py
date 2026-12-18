"""Scoped native numerical threads, within an admitted stage's CPU budget."""

from contextlib import contextmanager
from functools import wraps
import os
import sys


def reserved_stage_cpus():
    """CPUs of the current stage reservation (``SLICERDSPACE_STAGE_CPUS``), or None.

    Thread precedence for every stage: explicit user value, then this reservation,
    then the stage's built-in default. A missing or invalid value gives None.
    """
    value = os.environ.get('SLICERDSPACE_STAGE_CPUS', '').strip()
    try:
        count = int(value)
    except ValueError:
        return None
    return count if count >= 1 else None


def available_cpu_count(*, limits=None):
    """Bound automatic CPU parallelism by process affinity and Linux quotas."""
    try:
        count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        count = os.cpu_count() or 1
    if limits is None and sys.platform.startswith("linux"):
        from shared.hardware_adapt import linux_cgroup_limits

        limits = linux_cgroup_limits()
    return max(1, min(count, (limits or {}).get("cpu_limit") or count))


def effective_cpu_threads(requested=None, *, default=8):
    """Resolve effective CPU worker/thread count respecting stage reservations and host cores."""
    if requested is not None and int(requested) >= 1:
        return int(requested)
    reserved = reserved_stage_cpus()
    if reserved is not None:
        return int(reserved)
    return max(1, min(available_cpu_count(), int(default)))


@contextmanager
def numerical_threads(threads, *, workers=1):
    if threads is None:
        yield
        return
    if type(threads) is not int or threads < 1 or type(workers) is not int or workers < 1:
        raise ValueError('Numerical thread and worker counts must be positive integers')
    reservation = os.environ.get('SLICERDSPACE_STAGE_CPUS')
    if reservation and threads * workers > int(reservation):
        raise ValueError('Numerical workers/threads exceed the admitted CPU reservation')
    from threadpoolctl import threadpool_limits
    keys = (
        'OMP_NUM_THREADS',
        'OPENBLAS_NUM_THREADS',
        'MKL_NUM_THREADS',
        'VECLIB_MAXIMUM_THREADS',
        'NUMEXPR_NUM_THREADS',
    )
    previous = {key: os.environ.get(key) for key in keys}
    try:
        os.environ.update({key: str(threads) for key in keys})
        with threadpool_limits(limits=threads):
            yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def dki_threads(function):
    @wraps(function)
    def wrapped(config, *args, **kwargs):
        workers = (config.mkcurve_workers or 1) if config.fit_method.upper() == 'MKCURVE' else 1
        with numerical_threads(config.num_threads, workers=workers):
            return function(config, *args, **kwargs)
    return wrapped
