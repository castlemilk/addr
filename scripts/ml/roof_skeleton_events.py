"""Bound repeated skeleton events in a single-purpose roof prediction process."""

from contextlib import contextmanager

from py_straight_skeleton import algorithm


@contextmanager
def bounded_solver():
    """Keep the library's normal events, including its callbacks, until a candidate stalls."""
    previous = algorithm.GLOBAL_ALGORITHM_TRACER

    class Trace:
        def __getattr__(self, key):
            return getattr(previous, key)

        def on_step_begin(self, step, time, algorithm):
            # A triangular roof opening touching an exterior vertex can requeue the
            # same event indefinitely. Let the calling model try its other layouts.
            count = len(algorithm.original_edges)
            if step > max(2048, 12 * count * count):
                raise RuntimeError("roof skeleton exceeded its event budget")
            previous.on_step_begin(step, time, algorithm)

    algorithm.set_global_algorithm_tracer(Trace())
    try:
        yield
    finally:
        algorithm.set_global_algorithm_tracer(previous)
