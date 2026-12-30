from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from segd_imager.io.segd.reader import inspect_file, read_preview
from tests.fixture_factory import duration_record


class Rev1Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name)/'duration.sgd'

    def tearDown(self):
        self.tmp.cleanup()

    def inspect(self, raw):
        self.path.write_bytes(raw)
        return inspect_file(self.path, reader_profile='rev1-duration-8058')

    def test_explicit_profile_required(self):
        self.path.write_bytes(duration_record())
        self.assertEqual(inspect_file(self.path).errors[0]['code'], 'ProfileRequired')
        self.assertEqual(inspect_file(self.path, reader_profile='guess').errors[0]['code'], 'UnknownProfile')

    def test_known_samples_zero_extensions_and_skew_once(self):
        raw = duration_record()
        result = self.inspect(raw)
        self.assertEqual(result.errors, [])
        record = result.records[0]
        self.assertEqual((len(record.traces), record.ffid, record.sequence), (32,1701,0))
        self.assertEqual(record.traces[0].data_offset,276)
        self.assertEqual(record.traces[1].data_offset,320)
        for trace in record.traces:
            self.assertEqual(trace.dt,.001)
            self.assertEqual(trace.nsamples,6)
            self.assertEqual(trace.t0,139/256000)
        preview = read_preview(record)
        for values in preview.samples:
            np.testing.assert_array_equal(values,[0.,1.,-2.,3.5,-1.,0.])
            self.assertFalse(values.flags.writeable)
        self.assertEqual(record.metadata['acquisition_context'],'marine_navigation_tokens')
        self.assertEqual(self.path.read_bytes(),raw)

    def test_first_word_and_skew_not_channel_end(self):
        result = self.inspect(duration_record(start_2ms=4, skew=128,dt_us=2000))
        self.assertEqual(result.errors,[])
        trace = result.records[0].traces[0]
        self.assertEqual(trace.t0,.009)  # 8 ms + 0.5 * 2 ms exactly once.
        self.assertEqual(trace.dt,.002)

    def test_truncation_every_byte_and_extra_data_rejected(self):
        raw = duration_record(channels=1)
        for length in range(len(raw)):
            result = self.inspect(raw[:length])
            self.assertTrue(result.errors,f'Undetected truncation at {length}')
            self.assertFalse(result.records)
        self.assertEqual(self.inspect(raw+b'\0'*4).errors[0]['code'],'LengthConflict')
        self.assertEqual(self.inspect(raw+raw).errors[0]['code'],'LengthConflict')

    def test_conflicts_and_unsupported_variants(self):
        raw = duration_record(channels=2)
        for offset,value,expected in ((48,7,'TimingConflict'), (256+9,1,'InvalidHeader'),
                                      (75,0x13,'UnsupportedProfile'), (256+5,2,'InvalidHeader'),
                                      (24,1,'UnsupportedProfile'),(43,1,'UnsupportedRevision')):
            with self.subTest(offset=offset):
                changed = bytearray(raw)
                changed[offset]=value
                self.assertEqual(self.inspect(changed).errors[0]['code'],expected)

    def test_file_extent_does_not_determine_sample_count(self):
        raw = bytearray(duration_record(channels=1))
        raw[69] = 4  # Header requests eight samples; actual body has six.
        raw[48] = 8
        self.assertFalse(self.inspect(raw).records)
        self.assertEqual(self.inspect(raw).errors[0]['code'],'TruncatedSamples')
