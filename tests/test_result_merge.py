import sys
import types
import numpy as np
import pytest

# Mock the polyiou module since it requires a compiled C++ extension
_mock_polyiou = types.ModuleType('polyiou')
_mock_polyiou.__file__ = 'polyiou.py'
sys.modules['polyiou'] = _mock_polyiou
sys.modules['_polyiou'] = types.ModuleType('_polyiou')

from ResultMerge import py_cpu_nms, nmsbynamedict, poly2origpoly


class TestPyCpuNms:
    def test_no_overlap(self):
        dets = np.array([
            [0, 0, 10, 10, 0.9],
            [100, 100, 110, 110, 0.8],
        ])
        keep = py_cpu_nms(dets, thresh=0.5)
        assert len(keep) == 2

    def test_full_overlap_keeps_higher_score(self):
        dets = np.array([
            [0, 0, 10, 10, 0.9],
            [0, 0, 10, 10, 0.8],
        ])
        keep = py_cpu_nms(dets, thresh=0.3)
        assert len(keep) == 1
        assert keep[0] == 0  # highest score kept

    def test_partial_overlap(self):
        dets = np.array([
            [0, 0, 10, 10, 0.9],
            [5, 5, 15, 15, 0.8],
        ])
        keep = py_cpu_nms(dets, thresh=0.5)
        # IoU of these two boxes is ~25/175 ~ 0.14, below 0.5 threshold
        assert len(keep) == 2

    def test_single_detection(self):
        dets = np.array([[0, 0, 10, 10, 0.9]])
        keep = py_cpu_nms(dets, thresh=0.5)
        assert keep == [0]

    def test_order_by_score(self):
        dets = np.array([
            [0, 0, 10, 10, 0.5],
            [0, 0, 10, 10, 0.9],
            [0, 0, 10, 10, 0.7],
        ])
        keep = py_cpu_nms(dets, thresh=0.3)
        assert keep[0] == 1  # highest score

    def test_strict_threshold_suppresses_more(self):
        dets = np.array([
            [0, 0, 10, 10, 0.9],
            [2, 2, 12, 12, 0.8],
            [4, 4, 14, 14, 0.7],
        ])
        keep_strict = py_cpu_nms(dets, thresh=0.1)
        keep_loose = py_cpu_nms(dets, thresh=0.9)
        assert len(keep_strict) <= len(keep_loose)


class TestPoly2origpoly:
    def test_identity_at_origin_rate1(self):
        poly = [10, 20, 30, 40, 50, 60, 70, 80]
        result = poly2origpoly(poly, x=0, y=0, rate=1)
        assert result == [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]

    def test_offset(self):
        poly = [10, 20, 30, 40]
        result = poly2origpoly(poly, x=100, y=200, rate=1)
        assert result == [110.0, 220.0, 130.0, 240.0]

    def test_rate_scaling(self):
        poly = [10, 20, 30, 40]
        result = poly2origpoly(poly, x=0, y=0, rate=2)
        assert result == [5.0, 10.0, 15.0, 20.0]

    def test_offset_and_rate(self):
        poly = [10, 20]
        result = poly2origpoly(poly, x=10, y=20, rate=2)
        assert pytest.approx(result[0]) == 10.0  # (10+10)/2
        assert pytest.approx(result[1]) == 20.0  # (20+20)/2


class TestNmsByNameDict:
    def test_empty_dict(self):
        result = nmsbynamedict({}, py_cpu_nms, 0.5)
        assert result == {}

    def test_single_image(self):
        nameboxdict = {
            'img1': [[0, 0, 10, 10, 0.9], [0, 0, 10, 10, 0.8]]
        }
        result = nmsbynamedict(nameboxdict, py_cpu_nms, 0.3)
        assert 'img1' in result
        # Identical boxes should be suppressed to 1
        assert len(result['img1']) == 1

    def test_multiple_images(self):
        nameboxdict = {
            'img1': [[0, 0, 10, 10, 0.9]],
            'img2': [[0, 0, 10, 10, 0.8], [100, 100, 110, 110, 0.7]],
        }
        result = nmsbynamedict(nameboxdict, py_cpu_nms, 0.5)
        assert len(result['img1']) == 1
        assert len(result['img2']) == 2
