import os
import sys
import types
import tempfile
import shutil

import numpy as np
import pytest

# Mock polyiou before importing evaluation modules (requires compiled C++ ext)
if 'polyiou' not in sys.modules:
    _mock_polyiou = types.ModuleType('polyiou')
    _mock_polyiou.__file__ = 'polyiou.py'
    sys.modules['polyiou'] = _mock_polyiou
    sys.modules['_polyiou'] = types.ModuleType('_polyiou')

import dota_evaluation_task1 as eval_task1
import dota_evaluation_task2 as eval_task2


class TestParseGtTask1:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()

    def teardown_method(self):
        shutil.rmtree(self.tmpdir)

    def _write_gt(self, content):
        filepath = os.path.join(self.tmpdir, 'gt.txt')
        with open(filepath, 'w') as f:
            f.write(content)
        return filepath

    def test_parse_single_object(self):
        content = '100 200 300 200 300 400 100 400 ship 0\n'
        filepath = self._write_gt(content)
        objects = eval_task1.parse_gt(filepath)
        assert len(objects) == 1
        obj = objects[0]
        assert obj['name'] == 'ship'
        assert obj['difficult'] == 0
        assert obj['bbox'] == [100.0, 200.0, 300.0, 200.0,
                                300.0, 400.0, 100.0, 400.0]

    def test_parse_difficult_object(self):
        content = '100 200 300 200 300 400 100 400 ship 1\n'
        filepath = self._write_gt(content)
        objects = eval_task1.parse_gt(filepath)
        assert objects[0]['difficult'] == 1

    def test_parse_no_difficulty(self):
        content = '100 200 300 200 300 400 100 400 ship\n'
        filepath = self._write_gt(content)
        objects = eval_task1.parse_gt(filepath)
        assert objects[0]['difficult'] == 0

    def test_skip_short_lines(self):
        content = ('imagesource:GoogleEarth\n'
                   'gsd:0.5\n'
                   '100 200 300 200 300 400 100 400 ship 0\n')
        filepath = self._write_gt(content)
        objects = eval_task1.parse_gt(filepath)
        assert len(objects) == 1

    def test_multiple_objects(self):
        content = ('100 200 300 200 300 400 100 400 ship 0\n'
                   '10 20 50 20 50 60 10 60 plane 1\n')
        filepath = self._write_gt(content)
        objects = eval_task1.parse_gt(filepath)
        assert len(objects) == 2
        assert objects[0]['name'] == 'ship'
        assert objects[1]['name'] == 'plane'

    def test_empty_file(self):
        filepath = self._write_gt('')
        objects = eval_task1.parse_gt(filepath)
        assert objects == []


class TestParseGtTask2:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()

    def teardown_method(self):
        shutil.rmtree(self.tmpdir)

    def _write_gt(self, content):
        filepath = os.path.join(self.tmpdir, 'gt.txt')
        with open(filepath, 'w') as f:
            f.write(content)
        return filepath

    def test_parse_single_object(self):
        content = '100 200 300 200 300 400 100 400 ship 0\n'
        filepath = self._write_gt(content)
        objects = eval_task2.parse_gt(filepath)
        assert len(objects) == 1
        obj = objects[0]
        assert obj['name'] == 'ship'
        assert obj['difficult'] == 0
        # Task2 uses horizontal bounding box: (x1, y1, x3, y3)
        assert obj['bbox'] == [100, 200, 300, 400]

    def test_area_computation(self):
        content = '0 0 10 0 10 5 0 5 plane 0\n'
        filepath = self._write_gt(content)
        objects = eval_task2.parse_gt(filepath)
        assert objects[0]['area'] == 50

    def test_difficult_flag(self):
        content = '100 200 300 200 300 400 100 400 ship 1\n'
        filepath = self._write_gt(content)
        objects = eval_task2.parse_gt(filepath)
        assert objects[0]['difficult'] == 1

    def test_no_difficulty_defaults_zero(self):
        content = '100 200 300 200 300 400 100 400 ship\n'
        filepath = self._write_gt(content)
        objects = eval_task2.parse_gt(filepath)
        assert objects[0]['difficult'] == 0


class TestVocApTask1:
    def test_perfect_precision_recall(self):
        rec = np.array([0.5, 1.0])
        prec = np.array([1.0, 1.0])
        ap = eval_task1.voc_ap(rec, prec, use_07_metric=False)
        assert pytest.approx(ap, abs=0.01) == 1.0

    def test_zero_recall(self):
        rec = np.array([0.0])
        prec = np.array([0.0])
        ap = eval_task1.voc_ap(rec, prec, use_07_metric=False)
        assert ap == 0.0

    def test_07_metric_perfect(self):
        rec = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        prec = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        ap = eval_task1.voc_ap(rec, prec, use_07_metric=True)
        assert pytest.approx(ap, abs=0.01) == 1.0

    def test_07_metric_zero(self):
        rec = np.array([0.0])
        prec = np.array([0.0])
        ap = eval_task1.voc_ap(rec, prec, use_07_metric=True)
        assert ap == 0.0

    def test_decreasing_precision(self):
        rec = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        prec = np.array([1.0, 0.8, 0.6, 0.4, 0.2])
        ap = eval_task1.voc_ap(rec, prec, use_07_metric=False)
        assert 0.0 < ap < 1.0

    def test_single_detection(self):
        rec = np.array([1.0])
        prec = np.array([1.0])
        ap = eval_task1.voc_ap(rec, prec, use_07_metric=False)
        assert pytest.approx(ap, abs=0.01) == 1.0


class TestVocApTask2:
    def test_perfect_precision_recall(self):
        rec = np.array([0.5, 1.0])
        prec = np.array([1.0, 1.0])
        ap = eval_task2.voc_ap(rec, prec, use_07_metric=False)
        assert pytest.approx(ap, abs=0.01) == 1.0

    def test_07_metric(self):
        rec = np.linspace(0, 1, 11)
        prec = np.ones(11)
        ap = eval_task2.voc_ap(rec, prec, use_07_metric=True)
        assert pytest.approx(ap, abs=0.01) == 1.0

    def test_partial_precision(self):
        rec = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
        prec = np.array([1.0, 0.5, 0.33, 0.25, 0.2])
        ap_default = eval_task2.voc_ap(rec, prec, use_07_metric=False)
        ap_07 = eval_task2.voc_ap(rec, prec, use_07_metric=True)
        assert 0.0 < ap_default < 1.0
        assert 0.0 < ap_07 < 1.0
