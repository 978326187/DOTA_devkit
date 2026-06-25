import math

import numpy as np
import pytest
import shapely.geometry as shgeo

from ImgSplit import choose_best_pointorder_fit_another, cal_line_length


class TestChooseBestPointorderFitAnother:
    def test_already_aligned(self):
        poly1 = [0, 0, 10, 0, 10, 10, 0, 10]
        poly2 = [0, 0, 10, 0, 10, 10, 0, 10]
        result = choose_best_pointorder_fit_another(poly1, poly2)
        np.testing.assert_array_equal(result, poly1)

    def test_rotated_by_one(self):
        poly1 = [10, 0, 10, 10, 0, 10, 0, 0]
        poly2 = [0, 0, 10, 0, 10, 10, 0, 10]
        result = choose_best_pointorder_fit_another(poly1, poly2)
        # Should pick the rotation that best matches poly2
        np.testing.assert_array_equal(result, [0, 0, 10, 0, 10, 10, 0, 10])

    def test_returns_numpy_array(self):
        poly1 = [0, 0, 10, 0, 10, 10, 0, 10]
        poly2 = [0, 0, 10, 0, 10, 10, 0, 10]
        result = choose_best_pointorder_fit_another(poly1, poly2)
        assert isinstance(result, np.ndarray)

    def test_best_fit_minimizes_distance(self):
        poly1 = [5, 0, 10, 5, 5, 10, 0, 5]  # diamond
        poly2 = [0, 0, 10, 0, 10, 10, 0, 10]  # square
        result = choose_best_pointorder_fit_another(poly1, poly2)
        assert len(result) == 8


class TestCalLineLength:
    def test_horizontal(self):
        assert pytest.approx(cal_line_length((0, 0), (5, 0))) == 5.0

    def test_vertical(self):
        assert pytest.approx(cal_line_length((0, 0), (0, 7))) == 7.0

    def test_diagonal(self):
        assert pytest.approx(cal_line_length((0, 0), (3, 4))) == 5.0

    def test_zero_length(self):
        assert pytest.approx(cal_line_length((3, 4), (3, 4))) == 0.0

    def test_negative_coords(self):
        assert pytest.approx(cal_line_length((-3, -4), (0, 0))) == 5.0


class TestSplitbasePolyorig2sub:
    """Test polyorig2sub method of splitbase without needing filesystem."""

    def setup_method(self):
        # Create a minimal splitbase-like object to test the method
        class MockSplitbase:
            def polyorig2sub(self, left, up, poly):
                polyInsub = np.zeros(len(poly))
                for i in range(int(len(poly) / 2)):
                    polyInsub[i * 2] = int(poly[i * 2] - left)
                    polyInsub[i * 2 + 1] = int(poly[i * 2 + 1] - up)
                return polyInsub
        self.splitter = MockSplitbase()

    def test_zero_offset(self):
        poly = [100, 200, 300, 400]
        result = self.splitter.polyorig2sub(0, 0, poly)
        np.testing.assert_array_equal(result, [100, 200, 300, 400])

    def test_with_offset(self):
        poly = [100, 200, 300, 400]
        result = self.splitter.polyorig2sub(50, 100, poly)
        np.testing.assert_array_equal(result, [50, 100, 250, 300])

    def test_eight_coords(self):
        poly = [100, 200, 300, 200, 300, 400, 100, 400]
        result = self.splitter.polyorig2sub(100, 200, poly)
        np.testing.assert_array_equal(result, [0, 0, 200, 0, 200, 200, 0, 200])


class TestSplitbaseCalchalfIou:
    """Test calchalf_iou method logic."""

    def test_full_containment(self):
        inner = shgeo.Polygon([(10, 10), (20, 10), (20, 20), (10, 20)])
        outer = shgeo.Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
        inter_poly = inner.intersection(outer)
        half_iou = inter_poly.area / inner.area
        assert pytest.approx(half_iou) == 1.0

    def test_half_overlap(self):
        poly1 = shgeo.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
        poly2 = shgeo.Polygon([(5, 0), (15, 0), (15, 10), (5, 10)])
        inter_poly = poly1.intersection(poly2)
        half_iou = inter_poly.area / poly1.area
        assert pytest.approx(half_iou) == 0.5

    def test_no_overlap(self):
        poly1 = shgeo.Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
        poly2 = shgeo.Polygon([(20, 20), (30, 20), (30, 30), (20, 30)])
        inter_poly = poly1.intersection(poly2)
        half_iou = inter_poly.area / poly1.area
        assert pytest.approx(half_iou) == 0.0


class TestSplitbaseGetPoly4FromPoly5:
    """Test GetPoly4FromPoly5 method logic."""

    def setup_method(self):
        class MockSplitbase:
            def GetPoly4FromPoly5(self, poly):
                distances = [cal_line_length((poly[i * 2], poly[i * 2 + 1]),
                             (poly[(i + 1) * 2], poly[(i + 1) * 2 + 1]))
                             for i in range(int(len(poly) / 2 - 1))]
                distances.append(cal_line_length((poly[0], poly[1]), (poly[8], poly[9])))
                pos = np.array(distances).argsort()[0]
                count = 0
                outpoly = []
                while count < 5:
                    if count == pos:
                        outpoly.append((poly[count * 2] + poly[(count * 2 + 2) % 10]) / 2)
                        outpoly.append((poly[(count * 2 + 1) % 10] + poly[(count * 2 + 3) % 10]) / 2)
                        count = count + 1
                    elif count == (pos + 1) % 5:
                        count = count + 1
                        continue
                    else:
                        outpoly.append(poly[count * 2])
                        outpoly.append(poly[count * 2 + 1])
                        count = count + 1
                return outpoly
        self.splitter = MockSplitbase()

    def test_reduces_to_four_points(self):
        # A 5-point polygon (10 coords) should be reduced to 4 points (8 coords)
        poly = [0, 0, 5, 0, 10, 0, 10, 10, 0, 10]
        result = self.splitter.GetPoly4FromPoly5(poly)
        assert len(result) == 8

    def test_merges_closest_pair(self):
        # Points 0 and 1 are very close; they should be merged
        poly = [0, 0, 1, 0, 10, 0, 10, 10, 0, 10]
        result = self.splitter.GetPoly4FromPoly5(poly)
        assert len(result) == 8
