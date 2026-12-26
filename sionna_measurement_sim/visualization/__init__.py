"""Visualization helpers."""

from sionna_measurement_sim.visualization.config import (
    DEFAULT_VISUALIZATION_PLOTS,
    VisualizationRunConfig,
)


def __getattr__(name: str):
    # Loading YAML or running standalone propagation must not load PHY plotting code.
    if name in {"generate_visualization_report", "select_visualization_links"}:
        from sionna_measurement_sim.visualization import report

        return getattr(report, name)
    raise AttributeError(name)


__all__ = [
    "DEFAULT_VISUALIZATION_PLOTS",
    "VisualizationRunConfig",
    "generate_visualization_report",
    "select_visualization_links",
]
