"""Scientific display contracts for ordered extrema paths, without Qt."""
import hashlib
import unittest

import numpy as np

from segd_imager.render.traceplot import trace_segments


class TracePathTests(unittest.TestCase):
    def test_true_timing_visible_floor_ceil_and_one_neighbor(self):
        values = np.arange(100, dtype=np.float64)
        t0, dt = .1375, .002
        segments = trace_segments(values, t0, dt, (t0+10.25*dt, t0+20.25*dt), 100)
        self.assertEqual(len(segments), 1)
        indices, amplitudes = segments[0]
        np.testing.assert_array_equal(indices, np.arange(9, 23))
        np.testing.assert_array_equal(amplitudes, values[indices])
        self.assertEqual(indices.dtype, np.dtype('int64'))
        self.assertEqual(amplitudes.dtype, np.dtype('float64'))
        self.assertAlmostEqual(t0+indices[0]*dt, .1555)
        self.assertFalse(indices.flags.writeable)
        self.assertFalse(amplitudes.flags.writeable)

    def test_sparse_paths_keep_samples_at_available_resolution_and_clip_bounds(self):
        values = np.array([1., -2., 0., 4., -3.])
        [(indices, amplitudes)] = trace_segments(values, .25, .002, (.1, .5), 1)
        np.testing.assert_array_equal(indices, [0, 3, 4])
        np.testing.assert_array_equal(amplitudes, [1., 4., -3.])
        [(indices, amplitudes)] = trace_segments(values, .25, .002, (.25, .258), 2)
        np.testing.assert_array_equal(indices, np.arange(5))
        np.testing.assert_array_equal(amplitudes, values)
        self.assertEqual(trace_segments(values, .25, .002, (1., 2.), 20), [])
        self.assertEqual(trace_segments([], .25, .002, (.25, .5), 20), [])

    def test_nan_and_infinity_split_paths_before_compression(self):
        values = np.sin(np.arange(12000)*.13)
        values[3700:3710] = np.nan
        values[8400:8402] = np.inf
        segments = trace_segments(values, .05, .001, (.05, 12.049), 30)
        self.assertEqual(len(segments), 3)
        for (indices, amplitudes), bounds in zip(segments, ((0, 3699), (3710, 8399), (8402, 11999))):
            self.assertEqual((indices[0], indices[-1]), bounds)
            self.assertTrue(np.all(np.diff(indices) > 0))
            self.assertTrue(np.all(np.isfinite(values[indices[0]:indices[-1]+1])))
            np.testing.assert_array_equal(amplitudes, values[indices])
        self.assertTrue(all(a[-1] < b[0] for (a, _), (b, _) in zip(segments, segments[1:])))

    def test_narrow_positive_negative_spikes_and_endpoints_survive(self):
        values = np.zeros(10000)
        for index, amplitude in ((0, .1), (107, 11.), (3988, -17.), (3991, 23.), (9999, -.2)):
            values[index] = amplitude
        [(indices, amplitudes)] = trace_segments(values, .123, .001, (.123, 10.122), 100)
        self.assertTrue({0, 107, 3988, 3991, 9999}.issubset(set(indices)))
        self.assertLessEqual(len(indices), 4*102)
        self.assertTrue(np.all(np.diff(indices) > 0))
        self.assertEqual(float(amplitudes.max()), 23.)
        self.assertEqual(float(amplitudes.min()), -17.)
        np.testing.assert_array_equal(amplitudes, values[indices])

    def test_block_reversal_retains_extremum_time_order_instead_of_same_bar(self):
        # 125 Hz at 1 ms dt: one whole cycle per eight-sample pixel row.
        block = np.array([0., 2., 3., 1., 0., -2., -3., -1.])
        values = np.tile(block, 64)
        reversed_blocks = np.tile(block[::-1], 64)
        original = trace_segments(values, 0., .001, (0., .512), 64)[0]
        reverse = trace_segments(reversed_blocks, 0., .001, (0., .512), 64)[0]
        # Both have the same bin extrema, yet their extrema occur in a
        # different order. A path must retain that distinction.
        np.testing.assert_array_equal(original[0][:4], [0, 2, 6, 7])
        np.testing.assert_array_equal(reverse[0][:4], [0, 1, 5, 7])
        self.assertFalse(np.array_equal(original[0], reverse[0]))
        for indices, amplitudes in (original, reverse):
            self.assertTrue(np.all(np.diff(indices) > 0))
            self.assertEqual(set(amplitudes[:4]), {0., -1., -3., 3.})
        np.testing.assert_array_equal(original[1], values[original[0]])
        np.testing.assert_array_equal(reverse[1], reversed_blocks[reverse[0]])

    def test_sign_symmetry_and_negative_zero_are_preserved(self):
        values = np.sin(np.arange(6000)*.137)+.17*np.cos(np.arange(6000)*.293)
        positive = trace_segments(values, .23, .001, (.23, 6.229), 72)
        negative = trace_segments(-values, .23, .001, (.23, 6.229), 72)
        for (indices, amplitudes), (negative_indices, negative_amplitudes) in zip(positive, negative):
            np.testing.assert_array_equal(indices, negative_indices)
            np.testing.assert_array_equal(amplitudes, -negative_amplitudes)
        [(indices, amplitudes)] = trace_segments(np.full(1000, -0.), 0., .001, (0., .999), 10)
        self.assertTrue(np.all(amplitudes == 0.))
        self.assertTrue(np.all(np.signbit(amplitudes)))

    def test_fractional_window_jitter_keeps_pixel_extrema_in_time_order(self):
        t0, dt = .123456, .0007
        values = np.sin(np.arange(4000)*.31)+.5*np.cos(np.arange(4000)*.071)
        values[777], values[1999] = 20., -30.
        for jitter in (-.49, 0., .49):
            low, high = t0+(5.3+jitter)*dt, t0+(3500.1+jitter)*dt
            [(indices, amplitudes)] = trace_segments(values, t0, dt, (low, high), 137)
            self.assertTrue(np.all(np.diff(indices) > 0))
            self.assertTrue({777, 1999}.issubset(set(indices)))
            np.testing.assert_array_equal(amplitudes, values[indices])
            dense_indices = np.arange(int(np.floor((low-t0)/dt))-1,
                                      int(np.ceil((high-t0)/dt))+2)
            rows = np.floor((t0+dense_indices*dt-low)/(high-low)*137)
            kept = set(indices)
            for row in np.unique(rows):
                group = dense_indices[rows == row]
                expected = (group[0], group[-1], group[np.argmin(values[group])], group[np.argmax(values[group])])
                self.assertTrue(set(expected).issubset(kept))

    def test_source_buffers_flags_and_values_never_change(self):
        for readonly in (False, True):
            values = np.sin(np.arange(5000)*.121).astype(np.float64)
            values[2000] = np.nan
            values.setflags(write=not readonly)
            before = hashlib.sha256(values.tobytes()).hexdigest()
            segments = trace_segments(values, .1, .002, (.2, 9.), 80)
            self.assertEqual(values.flags.writeable, not readonly)
            self.assertEqual(before, hashlib.sha256(values.tobytes()).hexdigest())
            for indices, amplitudes in segments:
                self.assertFalse(np.shares_memory(amplitudes, values))
                with self.assertRaises(ValueError):
                    amplitudes[0] = 5.
                with self.assertRaises(ValueError):
                    indices[0] = 10

    def test_invalid_coordinates_fail_without_allocating_paths(self):
        valid = dict(t0=.1, dt=.001, time_window=(.1, 1.), pixels=100)
        invalid = (
            dict(t0=np.nan), dict(t0=np.inf), dict(dt=0.), dict(dt=-.001),
            dict(dt=np.nan), dict(dt=np.inf), dict(time_window=(.1, .1)),
            dict(time_window=(1., .1)), dict(time_window=(.1, np.inf)),
            dict(time_window=(np.nan, 1.)), dict(time_window=(.1,)),
            dict(pixels=0), dict(pixels=-1), dict(pixels=.5), dict(pixels=1.5),
            dict(pixels=np.nan), dict(pixels=np.inf), dict(pixels=True),
            dict(t0=-1e308, time_window=(1e308, 1.1e308)),
        )
        for change in invalid:
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    trace_segments(np.arange(100), **dict(valid, **change))
        for source in (np.zeros((2, 3)), np.array([1+2j])):
            with self.subTest(shape=source.shape):
                with self.assertRaises(ValueError):
                    trace_segments(source, **valid)


if __name__ == '__main__':
    unittest.main()
