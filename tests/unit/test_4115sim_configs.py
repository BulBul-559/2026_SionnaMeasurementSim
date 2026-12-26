"""Guard the paired, absolute-delay 4115sim recipes without requiring scene assets."""

from pathlib import Path

from sionna_measurement_sim.config.loader import load_config


def test_4115sim_recipe_matrix():
    root = Path("config/tasks/4115sim")
    groups = {p.parent for p in root.rglob("*.yaml")}
    assert groups
    carriers = {3_500_000_000, 2_412_000_000, 2_437_000_000, 2_462_000_000}
    expected = {(room, hz) for room in ("room02", "room03") for hz in carriers}
    destinations = set()
    for group in sorted(groups):
        seen = set()
        for path in sorted(group.glob("*.yaml")):
            cfg = load_config(path)
            case = (cfg.input.scene_id, cfg.carrier.center_frequency_hz)
            assert case not in seen, path
            seen.add(case)
            assert cfg.antenna.bs_array.pattern == cfg.antenna.ue_array.pattern == "hw_dipole", path
            assert not cfg.rt.normalize_delays and not cfg.rt.normalize_cfr, path
            assert not cfg.phy.enabled and cfg.output.profile == "full", path
            assert set(cfg.output.products) == {"cfr_truth", "cir_truth"}, path
            dest = Path(cfg.output.root_dir)
            assert dest not in destinations, path
            destinations.add(dest)
        assert seen == expected, group
