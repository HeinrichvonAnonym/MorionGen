import numpy as np
import pytest

from motiogen.evalkit.alignment.source_clocks import timecode_consistency


def test_original_epoch_subframes_and_midnight_wrap_are_compared_without_fitting():
    value = timecode_consistency(['23:59:59:239', '00:00:00:000'], np.array([86399999, 86400001]), 240)
    assert value['timecode_and_epoch_consistent'] and not value['time_offset_fitted']
    assert not value['physical_synchronization_qualified']


def test_wrong_clock_offset_fails_despite_regular_sampling():
    result = timecode_consistency(['00:00:00:000', '00:00:00:001'], np.array([100, 104]), 240)
    assert result['failed_frames'] == 2


@pytest.mark.parametrize('code', ['00:00:00:240', '24:00:00:000', '00:60:00:000', '0:0:0:0'])
def test_bad_timecode_domain_or_ambiguous_format_fails(code):
    with pytest.raises(ValueError): timecode_consistency([code], np.array([0]), 240)
