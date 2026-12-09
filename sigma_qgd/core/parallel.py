"""
Deterministic process-pool helpers for parallel seed execution on multi-core CPUs.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
from typing import Callable, Iterable, Iterator, List, Tuple, TypeVar, Union

T = TypeVar("T")
R = TypeVar("R")
OptionalWorkerSpec = Union[int, str, None]


def resolve_workers(workers: OptionalWorkerSpec, n_tasks: int) -> int:
    """Resolve worker count ('auto'/0 -> min(4, cpu_count, n_tasks))."""
    if n_tasks <= 1 or workers is None:
        return 1
    cpu_cnt = os.cpu_count() or 1
    if isinstance(workers, str):
        w_str = workers.strip().lower()
        if w_str in ("auto", "0"):
            return max(1, min(4, cpu_cnt, n_tasks))
        workers = int(w_str)
    w_int = int(workers)
    if w_int == 0:
        return max(1, min(4, cpu_cnt, n_tasks))
    return max(1, min(w_int, cpu_cnt, n_tasks))


def _init_worker_env() -> None:
    """Pin single-thread BLAS/OpenMP per worker process to avoid thread contention."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = "1"


def iter_parallel_tasks(
    worker_fn: Callable[[T], R],
    tasks: List[T],
    n_workers: OptionalWorkerSpec = 1,
) -> Iterator[Tuple[T, R]]:
    """
    Execute tasks sequentially when n_workers resolves to 1, or across a
    spawned ProcessPoolExecutor otherwise, yielding (task, result) as tasks finish.
    """
    w = resolve_workers(n_workers, len(tasks))
    if w <= 1:
        for task in tasks:
            yield task, worker_fn(task)
        return

    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=w,
        mp_context=ctx,
        initializer=_init_worker_env,
    ) as executor:
        future_to_task = {executor.submit(worker_fn, task): task for task in tasks}
        for future in concurrent.futures.as_completed(future_to_task):
            yield future_to_task[future], future.result()
