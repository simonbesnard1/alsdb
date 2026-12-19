# SPDX-License-Identifier: EUPL-1.2
# SPDX-FileCopyrightText: 2026 Simon Besnard
# SPDX-FileCopyrightText: 2026 Helmholtz Centre Potsdam - GFZ German Research Centre for Geosciences

"""Worker processes that survive the death of one of them (out of memory)."""

from __future__ import annotations

import logging
import multiprocessing
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from typing import Self

logger = logging.getLogger(__name__)


class RetryingProcessPool:
    """A spawn process pool whose items survive a worker's death.

    When a worker process dies (the kernel's out-of-memory killer under a
    Slurm memory limit: ``BrokenProcessPool``), the items in flight are
    retried in a new pool with half the workers, down to one; an item that
    kills a worker running alone raises ``RuntimeError``. The pool is kept
    between :meth:`map_unordered` calls (spawning workers costs seconds).

    *initargs_for(n)* gives the initializer's arguments for *n* workers (e.g.
    threads per worker). *describe(item)* names an item in messages.
    """

    def __init__(
        self,
        n_workers: int,
        initializer: Callable | None = None,
        initargs_for: Callable[[int], tuple] = lambda n: (),
        describe: Callable = repr,
    ) -> None:
        if n_workers < 1:
            raise ValueError("n_workers must be positive")
        self.n_workers = n_workers
        self._initializer = initializer
        self._initargs_for = initargs_for
        self._describe = describe
        self._pool: ProcessPoolExecutor | None = None

    def _start(self) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                self.n_workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=self._initializer,
                initargs=self._initargs_for(self.n_workers),
            )
        return self._pool

    def map_unordered(
        self, fn: Callable, items: Iterable, give_up: bool = False
    ) -> Iterator[tuple[object, Future]]:
        """Yield ``(item, future)`` as each item finishes, *future* done and not lost.

        ``future.result()`` returns the result or re-raises the item's own
        exception. At most two items per worker are in flight (one with a
        single worker, so a death names the item that caused it). An item that
        kills a worker running alone raises ``RuntimeError``; with *give_up*
        it is yielded instead, its future holding that error, and the other
        items go on.
        """
        items = iter(items)
        retry: list = []
        sentinel = object()

        def next_item():
            return retry.pop(0) if retry else next(items, sentinel)

        while True:
            pool = self._start()
            depth = 2 * self.n_workers if self.n_workers > 1 else 1
            inflight: dict[Future, object] = {}  # in submission order
            died = False
            while len(inflight) < depth and (item := next_item()) is not sentinel:
                inflight[pool.submit(fn, item)] = item
            while inflight and not died:
                done, _ = wait(inflight, return_when=FIRST_COMPLETED)
                for future in [f for f in inflight if f in done]:
                    if isinstance(future.exception(), BrokenProcessPool):
                        died = True
                        continue
                    item = inflight.pop(future)
                    yield item, future
                    if not died and (item := next_item()) is not sentinel:
                        inflight[pool.submit(fn, item)] = item
            if not died:
                return
            self.close()
            lost = list(inflight.values())
            if self.n_workers == 1:
                error = RuntimeError(
                    f"the worker process died on {self._describe(lost[0])} even alone "
                    "(out of memory?); run it on a node with more memory"
                )
                if not give_up:
                    raise error
                logger.error("%s", error)
                failed: Future = Future()
                failed.set_exception(error)
                yield lost[0], failed
                retry = lost[1:] + retry
                continue
            self.n_workers = max(1, self.n_workers // 2)
            logger.warning(
                "a worker process died (out of memory?); retrying %d items with %d workers",
                len(lost),
                self.n_workers,
            )
            retry = lost + retry

    def close(self, grace: float = 60.0) -> None:
        """Shut the workers down; terminate those still alive after *grace* seconds."""
        if self._pool is not None:
            _shutdown_pool(self._pool, grace)
            self._pool = None

    def __enter__(self) -> Self:
        """Return the pool; it is closed on leaving the ``with`` block."""
        return self

    def __exit__(self, *exc) -> None:
        """Close the pool."""
        self.close()


def _shutdown_pool(pool, grace=60.0):
    """Shut a process pool down without waiting forever for its workers to exit.

    ``with ProcessPoolExecutor()`` joins every worker without a limit, so one
    worker still waiting on S3 kept a job alive whose 784 tiles were all
    written (2.5 h, until Slurm cancelled it), and a job whose worker had
    already failed. Every item is finished before its result is returned, so
    workers still alive after *grace* seconds are terminated. Exits are
    watched on the process sentinels and only signals are sent: the pool's
    own management thread reaps the processes, and joining them here as well
    races with it.
    """
    import time
    from multiprocessing.connection import wait as ready

    processes = list((getattr(pool, "_processes", None) or {}).values())  # private, stable
    pool.shutdown(wait=False, cancel_futures=True)

    def wait_exits(waiting, timeout):
        deadline = time.monotonic() + timeout
        while waiting and (left := deadline - time.monotonic()) > 0:
            for sentinel in ready(list(waiting), left):
                waiting.pop(sentinel)
        return waiting

    alive = wait_exits({p.sentinel: p for p in processes}, grace)
    if alive:
        logger.warning("%d worker processes did not exit in %.0f s; terminating them",
                       len(alive), grace)  # fmt: skip
        for process in alive.values():
            process.terminate()
        for process in wait_exits(alive, 5).values():
            process.kill()
