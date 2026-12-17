"""Purged time-series split and allocation-mapping tests."""
import numpy as np
from hull_tactical_market_prediction.validation import purged_time_series_splits, return_to_allocation


def test_purged_splits_have_gap_and_no_overlap():
    splits = list(purged_time_series_splits(1000, n_splits=4, embargo=10, min_train=100))
    assert len(splits) == 4
    previous_val_end = 0
    for train_idx, val_idx in splits:
        assert len(train_idx) > 0 and len(val_idx) > 0
        assert train_idx[-1] < val_idx[0]
        assert val_idx[0] - train_idx[-1] - 1 >= 10
        assert val_idx[0] >= previous_val_end
        previous_val_end = int(val_idx[-1]) + 1


def test_allocation_is_bounded_and_monotone():
    low, mid, high = return_to_allocation(-0.02), return_to_allocation(0.0), return_to_allocation(0.02)
    assert 0.0 < low < mid < high < 2.0
    assert mid == 1.0
    assert np.isclose(return_to_allocation(0.006, bound=0.006, scale=3.0), np.tanh(3.0) + 1.0)
