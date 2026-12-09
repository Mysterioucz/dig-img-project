import numpy as np

from E1.template_features import FEATURE_COUNT, extract_candidates


def test_template_differencing_locates_added_and_removed_regions():
    template = np.full((240, 256, 3), 90, dtype=np.uint8)
    image = template.copy()
    image[22:38, 51:67] = 160
    image[118:138, 161:181] = 20

    boxes, features = extract_candidates(image, template)

    assert boxes.shape == (2, 4)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    np.testing.assert_allclose(centers[centers[:, 0].argsort()], [(59, 30), (171, 128)])
    assert features.shape == (2, FEATURE_COUNT)
    assert np.isfinite(features).all()
    assert not np.array_equal(features[0], features[1])

    empty_boxes, empty_features = extract_candidates(template, template)
    assert empty_boxes.shape == (0, 4)
    assert empty_features.shape == (0, FEATURE_COUNT)
