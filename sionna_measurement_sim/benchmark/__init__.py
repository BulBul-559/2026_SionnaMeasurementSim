"""Benchmark harness entry points."""


def __getattr__(name: str):
    if name in __all__:
        from sionna_measurement_sim.benchmark import runner

        return getattr(runner, name)
    raise AttributeError(name)


__all__ = [
    "run_rt_benchmark",
    "run_spectrum_benchmark",
    "run_write_benchmark",
]
