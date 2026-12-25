import numpy as np

from cross3r.filtering import crop_to_satellite, depth_edge, remove_outliers, sky_mask


def test_depth_edge_step():
    depth = np.full((32, 32), 10.0)
    depth[:, 16:] = 20.0
    edge = depth_edge(depth, rtol=0.03)
    expected = np.zeros((32, 32), bool)
    expected[:, 15:17] = True
    assert np.array_equal(edge, expected)


def test_depth_edge_smooth_and_invalid():
    depth = np.tile(10.0 * 1.01 ** np.arange(32), (32, 1))  # 1 % per pixel: below rtol over a 3 x 3 window
    assert not depth_edge(depth, rtol=0.03).any()
    depth[5, 5] = np.nan
    depth[20, 20] = 0.0
    edge = depth_edge(depth, rtol=0.03)
    assert edge[5, 5] and edge[20, 20]


def test_depth_edge_per_view():
    stack = np.stack([np.full((16, 16), 10.0), np.full((16, 16), 20.0)])
    assert not depth_edge(stack, rtol=0.03).any()


class StubSegmenter:
    """Sky everywhere; records how many images it saw."""

    def __init__(self, value=1.0):
        self.value = value
        self.seen = []

    def __call__(self, images):
        self.seen.append(len(images))
        return np.full(np.asarray(images).shape[:3], self.value)


def test_sky_mask_never_on_satellite():
    images = np.zeros((3, 24, 24, 3), np.uint8)
    stub = StubSegmenter()
    mask = sky_mask(images, ["satellite", "ground", "uav"], segmenter=stub)
    assert not mask[0].any()
    assert mask[1].all() and mask[2].all()
    assert stub.seen == [2]
    assert not sky_mask(images[:1], ["satellite"], segmenter=stub).any()
    assert stub.seen == [2]


def test_sky_mask_threshold_and_dilation():
    class Dot:
        def __init__(self, value):
            self.value = value

        def __call__(self, images):
            prob = np.zeros(np.asarray(images).shape[:3])
            prob[:, 12, 12] = self.value
            return prob

    images = np.zeros((1, 25, 25, 3), np.uint8)
    mask = sky_mask(images, ["ground"], segmenter=Dot(0.5), dilate_px=3)
    assert mask.sum() == 29  # the integer points of a radius-3 disc
    assert mask[0, 12, 9] and mask[0, 12, 15] and not mask[0, 12, 8]
    assert not sky_mask(images, ["ground"], segmenter=Dot(0.49), dilate_px=3).any()


def test_remove_outliers_drops_far_point():
    g = np.arange(30) * 0.1
    xx, yy = np.meshgrid(g, g)
    plane = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1)
    xyz = np.concatenate([plane, [[100.0, 100.0, 100.0]]])
    keep = remove_outliers(xyz, k=16, std=2.0)
    assert keep[:-1].all()
    assert not keep[-1]


def test_crop_to_satellite():
    xyz = np.array([[0.0, 0.0, 0.0], [59.0, -59.0, 5.0], [61.0, 0.0, 0.0], [0.0, -61.0, 0.0], [0.0, 0.0, -40.0],
                    [0.0, 0.0, 250.0]])
    assert crop_to_satellite(xyz, 60.0).tolist() == [True, True, False, False, True, True]
    assert crop_to_satellite(xyz, 60.0, (-30.0, 200.0)).tolist() == [True, True, False, False, False, False]
