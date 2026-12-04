from motiogen.evalkit.alignment.closure_completion_audit import timestamp_difference_roundoff


def test_absolute_epoch_boundary_uses_ulp_bound_without_allowing_long_gap():
    left=1_500_000_000.03;right=left+.1
    assert right-left<=.1+timestamp_difference_roundoff(left,right)
    assert timestamp_difference_roundoff(left,right)<1e-6
    right=left+.1001
    assert right-left>.1+timestamp_difference_roundoff(left,right)
    assert timestamp_difference_roundoff(0.,.1)<1e-15
