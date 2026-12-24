"""Fast tests of frame preparation. They need no downloaded data."""
import numpy as np

import config
from src.data import prepare_frame


def test_frame_shape_and_type():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    result = prepare_frame(frame)
    assert result.shape == (112, 112, 3)
    assert result.dtype == np.uint8


def test_colours_change_from_bgr_to_rgb():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[..., 0] = 200  # blue comes first in BGR
    result = prepare_frame(frame)
    assert (result[..., 2] == 200).all()  # blue comes last in RGB
    assert (result[..., 0] == 0).all()


def test_only_the_crop_is_kept():
    frame = np.full((360, 640, 3), 255, dtype=np.uint8)
    rows = slice(config.CROP_TOP, config.CROP_BOTTOM)
    columns = slice(config.CROP_LEFT, config.CROP_RIGHT)
    frame[rows, columns] = 10
    assert (prepare_frame(frame) == 10).all()
