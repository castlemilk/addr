import numpy as np
from PIL import Image
from scripts.ml.roof_terrace_evidence import RoofImage
from shapely.geometry import box


def test_a_photo_with_no_lines_in_it_has_no_segments():
    # OpenCV 5.1 answers with an empty array and earlier ones with None. Both mean no lines.
    view = RoofImage(Image.new("RGB", (220, 220), (128, 128, 128)), box(40, 40, 180, 180), 0.1)
    assert view.segments.shape == (0, 2, 2)


def test_no_lines_have_no_profiles():
    view = RoofImage(Image.new("RGB", (220, 220), (128, 128, 128)), box(40, 40, 180, 180), 0.1)
    none = np.zeros((0, 2, 2), np.float32)
    one = np.array([[[50, 60], [150, 60]]], np.float32)
    for image in (view.distance, view.rgb):
        assert view.sample(image, none, [-0.2, 0.2], 9).shape == (0, *view.sample(image, one, [-0.2, 0.2], 9).shape[1:])
