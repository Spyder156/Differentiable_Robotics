"""Catch swapped cell/view axes while packing synchronized source features."""
import numpy as np
from motor_fit import merge


def test_views_keep_cells_and_time_in_order():
    front = np.broadcast_to(np.arange(3*17).reshape(3,17,1),(3,17,32)).astype("e")
    wrist = front + np.float16(80)
    twins = merge(front,wrist,"dual").reshape(3,17,64)
    placebo = merge(front,wrist,"repeat").reshape(3,17,64)
    assert np.array_equal(twins[:,:,:32],front)
    assert np.array_equal(twins[:,:,32:],wrist)
    assert np.array_equal(placebo[:,:,:32],placebo[:,:,32:])
    assert np.array_equal(twins[:,:,:32],placebo[:,:,:32])
