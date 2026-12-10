import pytest
from vggt_tactile_vla.data.tactile_history import TactileHistoryWindow


@pytest.mark.parametrize('frames,tubelet', [(16,4),(10,2)])
@pytest.mark.parametrize('current', [0,2,8,15,20])
def test_start_padding_is_causal_and_never_wraps_episode(current,frames,tubelet):
    window = TactileHistoryWindow(frames=frames,tubelet_size=tubelet)
    padded=max(0,frames-1-current)
    indices, mask = window.padded_indices(current)
    assert len(indices) == len(mask) == frames
    assert sum(mask) == padded
    assert all(0 <= i <= current for i in indices)
    assert indices[-1] == current and not mask[-1]
    assert indices == (0,) * padded + tuple(range(max(0, current - frames + 1), current + 1))
    assert mask == (True,) * padded + (False,) * (frames - padded)
    assert window.nominal_time_offsets[0]==-(frames-1)/20
