import os
import math
import tempfile
import shutil

import numpy as np
import pytest

import dota_utils as util


class TestCustombasename:
    def test_simple_path(self):
        assert util.custombasename('/path/to/file.txt') == 'file'

    def test_path_with_multiple_dots(self):
        assert util.custombasename('/path/to/my.file.txt') == 'my.file'

    def test_no_extension(self):
        assert util.custombasename('/path/to/file') == 'file'

    def test_just_filename(self):
        assert util.custombasename('file.png') == 'file'

    def test_empty_extension(self):
        assert util.custombasename('file.') == 'file'


class TestGetFileFromThisRootDir:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        # Create test files
        open(os.path.join(self.tmpdir, 'a.txt'), 'w').close()
        open(os.path.join(self.tmpdir, 'b.png'), 'w').close()
        open(os.path.join(self.tmpdir, 'c.txt'), 'w').close()
        subdir = os.path.join(self.tmpdir, 'sub')
        os.makedirs(subdir)
        open(os.path.join(subdir, 'd.txt'), 'w').close()

    def teardown_method(self):
        shutil.rmtree(self.tmpdir)

    def test_get_all_files(self):
        files = util.GetFileFromThisRootDir(self.tmpdir)
        assert len(files) == 4

    def test_filter_by_extension(self):
        files = util.GetFileFromThisRootDir(self.tmpdir, ext=['txt'])
        basenames = [os.path.basename(f) for f in files]
        assert 'a.txt' in basenames
        assert 'c.txt' in basenames
        assert 'd.txt' in basenames
        assert 'b.png' not in basenames

    def test_filter_by_png(self):
        files = util.GetFileFromThisRootDir(self.tmpdir, ext=['png'])
        assert len(files) == 1
        assert os.path.basename(files[0]) == 'b.png'

    def test_empty_directory(self):
        emptydir = tempfile.mkdtemp()
        try:
            files = util.GetFileFromThisRootDir(emptydir)
            assert files == []
        finally:
            shutil.rmtree(emptydir)


class TestTuplePoly2Poly:
    def test_basic_conversion(self):
        poly = [(0, 0), (1, 0), (1, 1), (0, 1)]
        result = util.TuplePoly2Poly(poly)
        assert result == [0, 0, 1, 0, 1, 1, 0, 1]

    def test_float_values(self):
        poly = [(1.5, 2.5), (3.5, 4.5), (5.5, 6.5), (7.5, 8.5)]
        result = util.TuplePoly2Poly(poly)
        assert result == [1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]


class TestDots4ToRec4:
    def test_axis_aligned_rect(self):
        poly = [(0, 0), (10, 0), (10, 5), (0, 5)]
        xmin, ymin, xmax, ymax = util.dots4ToRec4(poly)
        assert xmin == 0
        assert ymin == 0
        assert xmax == 10
        assert ymax == 5

    def test_rotated_quad(self):
        poly = [(5, 0), (10, 5), (5, 10), (0, 5)]
        xmin, ymin, xmax, ymax = util.dots4ToRec4(poly)
        assert xmin == 0
        assert ymin == 0
        assert xmax == 10
        assert ymax == 10


class TestDots4ToRec8:
    def test_conversion(self):
        poly = [(0, 0), (10, 0), (10, 5), (0, 5)]
        result = util.dots4ToRec8(poly)
        assert result == (0, 0, 10, 0, 10, 5, 0, 5)


class TestDots2ToRec8:
    def test_conversion(self):
        rec = [0, 0, 10, 5]
        result = util.dots2ToRec8(rec)
        assert result == (0, 0, 10, 0, 10, 5, 0, 5)


class TestParseDotaPoly:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()

    def teardown_method(self):
        shutil.rmtree(self.tmpdir)

    def _write_label(self, content):
        filepath = os.path.join(self.tmpdir, 'test.txt')
        with open(filepath, 'w') as f:
            f.write(content)
        return filepath

    def test_parse_single_object(self):
        content = '100 200 300 200 300 400 100 400 ship 0\n'
        filepath = self._write_label(content)
        objects = util.parse_dota_poly(filepath)
        assert len(objects) == 1
        obj = objects[0]
        assert obj['name'] == 'ship'
        assert obj['difficult'] == '0'
        assert obj['poly'] == [(100.0, 200.0), (300.0, 200.0),
                                (300.0, 400.0), (100.0, 400.0)]
        assert obj['area'] > 0

    def test_parse_multiple_objects(self):
        content = ('100 200 300 200 300 400 100 400 ship 0\n'
                   '10 20 30 20 30 40 10 40 plane 1\n')
        filepath = self._write_label(content)
        objects = util.parse_dota_poly(filepath)
        assert len(objects) == 2
        assert objects[0]['name'] == 'ship'
        assert objects[1]['name'] == 'plane'
        assert objects[1]['difficult'] == '1'

    def test_skip_short_lines(self):
        content = ('imagesource:GoogleEarth\n'
                   'gsd:0.5\n'
                   '100 200 300 200 300 400 100 400 ship 0\n')
        filepath = self._write_label(content)
        objects = util.parse_dota_poly(filepath)
        assert len(objects) == 1
        assert objects[0]['name'] == 'ship'

    def test_no_difficulty_field(self):
        content = '100 200 300 200 300 400 100 400 ship\n'
        filepath = self._write_label(content)
        objects = util.parse_dota_poly(filepath)
        assert len(objects) == 1
        assert objects[0]['difficult'] == '0'

    def test_empty_file(self):
        filepath = self._write_label('')
        objects = util.parse_dota_poly(filepath)
        assert objects == []


class TestParseDotaPoly2:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()

    def teardown_method(self):
        shutil.rmtree(self.tmpdir)

    def test_parse_returns_flat_int_poly(self):
        filepath = os.path.join(self.tmpdir, 'test.txt')
        with open(filepath, 'w') as f:
            f.write('100 200 300 200 300 400 100 400 ship 0\n')
        objects = util.parse_dota_poly2(filepath)
        assert len(objects) == 1
        obj = objects[0]
        assert obj['poly'] == [100, 200, 300, 200, 300, 400, 100, 400]
        assert all(isinstance(v, int) for v in obj['poly'])


class TestParseDotaRec:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()

    def teardown_method(self):
        shutil.rmtree(self.tmpdir)

    def test_parse_returns_bndbox(self):
        filepath = os.path.join(self.tmpdir, 'test.txt')
        with open(filepath, 'w') as f:
            f.write('100 200 300 200 300 400 100 400 ship 0\n')
        objects = util.parse_dota_rec(filepath)
        assert len(objects) == 1
        obj = objects[0]
        xmin, ymin, xmax, ymax = obj['bndbox']
        assert xmin == 100
        assert ymin == 200
        assert xmax == 300
        assert ymax == 400


class TestPolygonToRotRectangle:
    @pytest.fixture(autouse=True)
    def _check_numpy_compat(self):
        # polygonToRotRectangle uses np.reshape(newshape=...) which was
        # deprecated/removed in NumPy 2.x; skip if incompatible.
        try:
            np.reshape(np.array([1, 2]), newshape=(2,))
        except TypeError:
            pytest.skip("np.reshape 'newshape' kwarg unsupported in this NumPy version")

    def test_axis_aligned_rect(self):
        bbox = [0, 0, 10, 0, 10, 5, 0, 5]
        result = util.polygonToRotRectangle(bbox)
        cx, cy, w, h, theta = result
        assert pytest.approx(cx, abs=0.5) == 5.0
        assert pytest.approx(cy, abs=0.5) == 2.5
        assert w > 0
        assert h > 0

    def test_returns_five_elements(self):
        bbox = [0, 0, 10, 0, 10, 5, 0, 5]
        result = util.polygonToRotRectangle(bbox)
        assert len(result) == 5

    def test_square(self):
        bbox = [0, 0, 10, 0, 10, 10, 0, 10]
        result = util.polygonToRotRectangle(bbox)
        cx, cy, w, h, theta = result
        assert pytest.approx(cx, abs=0.5) == 5.0
        assert pytest.approx(cy, abs=0.5) == 5.0


class TestCalLineLength:
    def test_horizontal_line(self):
        length = util.cal_line_length([0, 0], [3, 0])
        assert pytest.approx(length) == 3.0

    def test_vertical_line(self):
        length = util.cal_line_length([0, 0], [0, 4])
        assert pytest.approx(length) == 4.0

    def test_diagonal_line(self):
        length = util.cal_line_length([0, 0], [3, 4])
        assert pytest.approx(length) == 5.0

    def test_same_point(self):
        length = util.cal_line_length([5, 5], [5, 5])
        assert pytest.approx(length) == 0.0


class TestGetBestBeginPoint:
    def test_axis_aligned_rect(self):
        coordinate = [[0, 0], [10, 0], [10, 5], [0, 5]]
        result = util.get_best_begin_point(coordinate)
        assert len(result) == 4
        # The first point should be closest to the top-left
        assert result[0] == [0, 0]

    def test_rotated_input(self):
        coordinate = [[10, 0], [10, 5], [0, 5], [0, 0]]
        result = util.get_best_begin_point(coordinate)
        assert len(result) == 4
        # Should reorder so the top-left aligned point comes first
        assert result[0] == [0, 0]

    def test_returns_four_points(self):
        coordinate = [[5, 0], [10, 5], [5, 10], [0, 5]]
        result = util.get_best_begin_point(coordinate)
        assert len(result) == 4


class TestWordname15:
    def test_has_15_classes(self):
        assert len(util.wordname_15) == 15

    def test_contains_expected_classes(self):
        assert 'plane' in util.wordname_15
        assert 'ship' in util.wordname_15
        assert 'helicopter' in util.wordname_15
        assert 'harbor' in util.wordname_15
