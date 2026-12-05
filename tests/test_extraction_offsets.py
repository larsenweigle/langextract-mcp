import unittest
from types import SimpleNamespace

import langextract as lx

from langextract_mcp.server import ExtractionConfig, _format_extraction_result


class ExtractionOffsetsTest(unittest.TestCase):
    def test_interval_missing_and_legacy_offsets(self):
        status = lx.data.AlignmentStatus.MATCH_EXACT
        document = SimpleNamespace(document_id='demo', extractions=[
            lx.data.Extraction('city', 'القاهرة', char_interval=lx.data.CharInterval(0, 7), alignment_status=status),
            lx.data.Extraction('city', 'unknown'),
            SimpleNamespace(extraction_class='city', extraction_text='ABC', attributes=None, start_char=2, end_char=5),
        ])
        rows = _format_extraction_result(document, ExtractionConfig())['extractions']
        self.assertEqual([(r['start_char'], r['end_char'], r['alignment_status']) for r in rows], [
            (0, 7, status.value), (None, None, None), (2, 5, None),
        ])
