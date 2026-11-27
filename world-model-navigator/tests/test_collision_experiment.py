import numpy as np
from collision_experiment import targeted

def test_targeted_data_are_reproducible_and_have_contacts():
    a, b, c, _ = targeted(17, 30)
    a2, b2, c2, _ = targeted(17, 30)
    np.testing.assert_array_equal(a, a2)
    np.testing.assert_array_equal(b, b2)
    np.testing.assert_array_equal(c, c2)
    assert c.any()
    assert (~c).any()
