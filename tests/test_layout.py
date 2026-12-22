import pytest
from shapely.geometry import box

from oqe.layout import Layout


def test_overlapping_nets_rejected():
    with pytest.raises(ValueError, match="overlap"):
        Layout(nets={"ground": box(0, 0, 10, 10), "a": box(5, 5, 8, 8)}, window=(0, 0, 10, 10))


def test_missing_ground_rejected():
    with pytest.raises(ValueError, match="ground"):
        Layout(nets={"a": box(0, 0, 1, 1)}, window=(0, 0, 10, 10))


def test_nets_clipped_to_window():
    lay = Layout(nets={"ground": box(-5, -5, 20, 20).difference(box(2, 2, 8, 8)),
                       "a": box(3, 3, 7, 7)}, window=(0, 0, 10, 10))
    assert lay.nets["ground"].bounds == (0.0, 0.0, 10.0, 10.0)
    assert lay.signal_nets == ["a"]


def test_from_metal_splits_by_connectivity_and_labels():
    ground = box(0, 0, 100, 100).difference(box(20, 20, 80, 80))
    pad1, pad2 = box(30, 30, 45, 70), box(55, 30, 70, 70)
    lay = Layout.from_metal(ground.union(pad1).union(pad2), (0, 0, 100, 100),
                            names=[("ground", ground), ("left", pad1), ("right", pad2)],
                            ground_hint="ground")
    assert lay.ground == "ground"
    assert set(lay.nets) == {"ground", "left", "right"}
    assert lay.nets["left"].area == pytest.approx(15 * 40)
