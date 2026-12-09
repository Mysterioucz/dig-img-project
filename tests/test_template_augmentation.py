import numpy as np

from E1.template_svm import train_variants


def test_train_variants_transform_image_template_and_boxes_together():
    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    gt = np.array([[0, 0.2, 0.7, 0.1, 0.2, 1]])

    variants = list(train_variants(image, image, gt, augment=True))

    assert len(variants) == 4
    for variant in variants[1:3]:
        np.testing.assert_array_equal(variant[0], variant[1])
    np.testing.assert_allclose(variants[1][2][0, 1:5], [0.8, 0.7, 0.1, 0.2])
    np.testing.assert_allclose(variants[2][2][0, 1:5], [0.2, 0.3, 0.1, 0.2])
    np.testing.assert_allclose(gt[0, 1:5], [0.2, 0.7, 0.1, 0.2])
    np.testing.assert_array_equal(variants[3][1], image)
    np.testing.assert_array_equal(variants[3][2], gt)

