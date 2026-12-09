import numpy as np

from E1.compare_template_augmentation import scores_at, select_threshold


def test_validation_cutoff_and_macro_scores():
    # One correct detection per class and one higher-confidence false detection in class zero.
    data = (np.array([0.9] * 6 + [0.95]), np.array(list(range(6)) + [0]),
            np.array([True] * 6 + [False]), np.ones(6, dtype=int))
    assert select_threshold(data) == 0.9
    precision, recall, f1 = scores_at(data, [0.9, 0.95])
    assert np.isclose(precision[0], 11 / 12)
    assert recall[0] == 1
    assert np.isclose(f1[0], (5 + 2 / 3) / 6)
    assert f1[1] == 0
