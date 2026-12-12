"""Run with each image's own interpreter and locked runtime dependencies."""
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory


class ImageTests(unittest.TestCase):
    def test_ingest(self):
        from services.ingest import main
        with TemporaryDirectory() as root, patch.object(main, 'DATA', Path(root)):
            path = Path(root)/'raw/r.pdf'
            path.parent.mkdir()
            path.write_bytes(b'%PDF-incorrect')
            with self.assertRaisesRegex(ValueError, 'Source changed'):
                main.collect(dict(filename='r.pdf', sha256='wrong', id='pdf'), None)

    def test_chunk(self):
        from services.chunk.main import build_chunks
        cell = dict(criterion_name='Task Response', text='Details', source_sha256='ab')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            build_chunks([cell, cell])

    def test_index(self):
        from services.index import main
        with patch.object(main, 'read_json', return_value={}), patch.object(Path, 'read_text', return_value=''), \
                patch.object(main, 'embedder') as embed, patch.object(Path, 'rglob', return_value=[]):
            embed.return_value.embed.return_value = []
            with self.assertRaisesRegex(ValueError, 'Missing ONNX'):
                main.main()

    def test_api(self):
        from services.api.main import EssayRequest
        with self.assertRaises(ValueError):
            EssayRequest(prompt='Should cities expand?', essay=' ')

    def test_web(self):
        from services.web.main import home, STATIC
        self.assertEqual(home().path, STATIC/'index.html')
        self.assertIn('writing-workspace', Path(home().path).read_text())


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0], 'ImageTests.test_' + sys.argv[1]])
