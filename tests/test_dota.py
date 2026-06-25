import os
import tempfile
import shutil

import pytest

from DOTA import _isArrayLike, DOTA


class TestIsArrayLike:
    def test_list(self):
        assert _isArrayLike([1, 2, 3]) is True

    def test_tuple(self):
        assert _isArrayLike((1, 2, 3)) is True

    def test_string(self):
        assert _isArrayLike('hello') is False

    def test_set(self):
        assert _isArrayLike({1, 2, 3}) is True

    def test_empty_list(self):
        assert _isArrayLike([]) is True

    def test_int(self):
        assert _isArrayLike(42) is False

    def test_none(self):
        assert _isArrayLike(None) is False

    def test_dict(self):
        assert _isArrayLike({'a': 1}) is True

    def test_generator(self):
        # generators have __iter__ but not __len__
        gen = (x for x in range(3))
        assert _isArrayLike(gen) is False


class TestDOTAClass:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.labeldir = os.path.join(self.tmpdir, 'labelTxt')
        self.imagedir = os.path.join(self.tmpdir, 'images')
        os.makedirs(self.labeldir)
        os.makedirs(self.imagedir)

    def teardown_method(self):
        shutil.rmtree(self.tmpdir)

    def _write_label(self, name, content):
        filepath = os.path.join(self.labeldir, name + '.txt')
        with open(filepath, 'w') as f:
            f.write(content)

    def test_init_and_index(self):
        self._write_label('img1',
                          '100 200 300 200 300 400 100 400 ship 0\n'
                          '10 20 50 20 50 60 10 60 plane 0\n')
        dota = DOTA(self.tmpdir)
        assert 'img1' in dota.imglist
        assert len(dota.ImgToAnns['img1']) == 2

    def test_getImgIds_all(self):
        self._write_label('img1', '100 200 300 200 300 400 100 400 ship 0\n')
        self._write_label('img2', '10 20 50 20 50 60 10 60 plane 0\n')
        dota = DOTA(self.tmpdir)
        ids = dota.getImgIds()
        assert len(ids) == 2
        assert 'img1' in ids
        assert 'img2' in ids

    def test_getImgIds_by_category(self):
        self._write_label('img1', '100 200 300 200 300 400 100 400 ship 0\n')
        self._write_label('img2', '10 20 50 20 50 60 10 60 plane 0\n')
        self._write_label('img3',
                          '100 200 300 200 300 400 100 400 ship 0\n'
                          '10 20 50 20 50 60 10 60 plane 0\n')
        dota = DOTA(self.tmpdir)
        ship_imgs = dota.getImgIds(catNms=['ship'])
        assert 'img1' in ship_imgs
        assert 'img3' in ship_imgs
        assert 'img2' not in ship_imgs

    def test_getImgIds_intersection(self):
        self._write_label('img1',
                          '100 200 300 200 300 400 100 400 ship 0\n'
                          '10 20 50 20 50 60 10 60 plane 0\n')
        self._write_label('img2', '100 200 300 200 300 400 100 400 ship 0\n')
        dota = DOTA(self.tmpdir)
        both = dota.getImgIds(catNms=['ship', 'plane'])
        assert 'img1' in both
        assert 'img2' not in both

    def test_loadAnns_all(self):
        self._write_label('img1',
                          '100 200 300 200 300 400 100 400 ship 0\n'
                          '10 20 50 20 50 60 10 60 plane 0\n')
        dota = DOTA(self.tmpdir)
        anns = dota.loadAnns(imgId='img1')
        assert len(anns) == 2

    def test_loadAnns_filtered(self):
        self._write_label('img1',
                          '100 200 300 200 300 400 100 400 ship 0\n'
                          '10 20 50 20 50 60 10 60 plane 0\n')
        dota = DOTA(self.tmpdir)
        anns = dota.loadAnns(catNms=['ship'], imgId='img1')
        assert len(anns) == 1
        assert anns[0]['name'] == 'ship'

    def test_loadAnns_no_match(self):
        self._write_label('img1', '100 200 300 200 300 400 100 400 ship 0\n')
        dota = DOTA(self.tmpdir)
        anns = dota.loadAnns(catNms=['helicopter'], imgId='img1')
        assert anns == []

    def test_empty_dataset(self):
        dota = DOTA(self.tmpdir)
        assert dota.imglist == []
        assert dota.getImgIds() == []
