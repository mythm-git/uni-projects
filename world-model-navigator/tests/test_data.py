import numpy as np
from train import collect

def test_dataset_reproducible_and_separate_seeds():
    x, y, c, _ = collect(42, 2, steps=15)
    x2, y2, c2, _ = collect(42, 2, steps=15)
    np.testing.assert_array_equal(x, x2)
    np.testing.assert_array_equal(y, y2)
    np.testing.assert_array_equal(c, c2)
    other, _, _, _ = collect(100042, 2, steps=15)
    assert not np.array_equal(x, other)
