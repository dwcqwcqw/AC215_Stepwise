import pytest

from ms3.local_baseline import rounded


@pytest.mark.parametrize('value',[float('nan'),float('inf'),float('-inf')])
def test_nonfinite_model_scores_are_rejected_before_metric_selection(value):
    import numpy as np
    with pytest.raises(ValueError,match='nonfinite'):
        rounded(np.array([[6.,6.,value,7.]]))


def test_numeric_outputs_use_the_registered_bounded_half_band_grid():
    import numpy as np
    assert rounded(np.array([-.2,4.24,6.26,9.1])).tolist()==[0.,4.,6.5,9.]
