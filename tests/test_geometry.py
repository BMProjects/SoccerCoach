import numpy as np

from soccercoach.geometry import (
    apply_homography,
    compute_homography,
    reproj_confidence,
)


def test_homography_roundtrip_identity_like():
    # 已知对应：像素矩形四角 -> 球场四角，应精确求解
    image_pts = np.array([[100, 100], [1180, 100], [1180, 620], [100, 620]], dtype=float)
    pitch_pts = np.array([[-52.5, 34], [52.5, 34], [52.5, -34], [-52.5, -34]], dtype=float)
    H, rmse = compute_homography(image_pts, pitch_pts)
    assert rmse < 1e-6
    recovered = apply_homography(H, image_pts)
    np.testing.assert_allclose(recovered, pitch_pts, atol=1e-6)


def test_homography_needs_four_points():
    import pytest

    with pytest.raises(ValueError):
        compute_homography(np.zeros((3, 2)), np.zeros((3, 2)))


def test_reproj_confidence_monotonic_decreasing():
    assert reproj_confidence(0.0) == 1.0
    assert reproj_confidence(1.0) > reproj_confidence(3.0)
    assert 0.0 < reproj_confidence(10.0) < 1.0
