"""Independent structural boundary fixtures for the selected source observations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from segd_imager.io.segd.reader import inspect_file, read_preview
from tests.fixture_factory import record


class RevisionFieldBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.path=Path(self.tmp.name)/'boundary.segd'

    def tearDown(self):
        self.tmp.cleanup()

    def test_legacy_gh2_expanded_counts_use_field_specific_two_byte_widths(self):
        # R3 7.2 PDF34 / 8.2 PDF43-44; R2 7.2 PDF32 / 8.2 PDF41.
        # A literal fixture crosses 255 and separates adjacent count fields.
        # The misleading general range notes must not turn them into 3/4 bytes.
        for revision in ('2.0','2.1'):
            raw=bytearray(record(revision,channels=1))
            raw[30:32]=b'\xff\xff'
            raw[32+5:32+7]=b'\x01\x00'  # 256 extended blocks
            raw[32+7:32+9]=b'\x00\x01'  # one external block
            raw[32+12:32+14]=b'\x01\x00'  # 256 trailer blocks
            raw[96:96]=bytes(257*32)
            raw.extend(bytes(256*32))
            self.path.write_bytes(raw)
            with self.subTest(revision=revision):
                result=inspect_file(self.path)
                self.assertEqual(result.errors,[])
                item=result.records[0]
                self.assertEqual(item.metadata['header_bytes'],8320)
                self.assertEqual(item.traces[0].data_offset,8372)
                self.assertEqual(item.metadata['trailer_blocks'],256)
                self.assertEqual(item.end,16588)
                np.testing.assert_array_equal(read_preview(item).samples[0],[0.,1.,-2.,3.5,-1.,0.])
                self.assertEqual(self.path.read_bytes(),raw)

    def test_unknown_size_modern_trailer_is_not_guessed(self):
        for revision in ('3.0','3.1'):
            raw=bytearray(record(revision,channels=1))
            raw[32+12:32+16]=b'\xff\xff\xff\xff'
            self.path.write_bytes(raw)
            with self.subTest(revision=revision):
                result=inspect_file(self.path)
                self.assertEqual(result.records,[])
                self.assertEqual(result.errors[0]['code'],'UnsupportedTrailer')
                self.assertEqual(result.quarantine[0]['start_offset'],0)
                self.assertEqual(result.quarantine[0]['end_offset'],len(raw))

    def test_legacy_zero_channel_set_count_is_not_safe_metadata(self):
        for revision in ('2.0','2.1'):
            for expanded in (False,True):
                raw=bytearray(record(revision,channels=1)[:64])
                raw[28]=255 if expanded else 0
                raw[32+3:32+5]=b'\0\0'
                self.path.write_bytes(raw)
                with self.subTest(revision=revision,expanded=expanded):
                    result=inspect_file(self.path)
                    self.assertEqual(result.records,[])
                    self.assertEqual(result.errors[0]['code'],'InvalidCount')
                    self.assertEqual(result.report()['summary']['safe_records'],0)

    def test_legacy_base_interval_obeys_the_standard_value_set(self):
        for revision in ('2.0','2.1'):
            for value in (0,1,2,3,4,8,16,32,64,128,255):
                raw=bytearray(record(revision,channels=1))
                raw[22]=value
                self.path.write_bytes(raw)
                with self.subTest(revision=revision,value=value):
                    result=inspect_file(self.path)
                    if value in (1,2,4,8,16,32,64,128):
                        self.assertEqual(result.errors,[])
                        self.assertEqual(result.records[0].traces[0].dt,value/16000.)
                    else:
                        self.assertEqual(result.records,[])
                        self.assertEqual(result.errors[0]['code'],'InvalidSampleInterval')


if __name__=='__main__':unittest.main()
