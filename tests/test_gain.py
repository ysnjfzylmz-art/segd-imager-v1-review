"""Independent analytic amplitudes, native clocks, safety and mask identities."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from segd_imager.io.segd.reader import Trace
from segd_imager.render.gain import (
    ALGORITHM_VERSION, GAIN_MIN, GAIN_MAX, MAX_KNOTS, MAX_SAMPLES, MAX_TRACES,
    GainParameters, compute_display_gain, db_to_factor, factor_to_db,
    validate_gain_parameters,
)


def inputs(values, dt=.001, t0=.1375, nsamples=None):
    arrays = [np.asarray(a, dtype=np.float64) for a in values]
    traces = [Trace(j+1, 1, 1, 0, len(a) if nsamples is None else nsamples, dt, t0, 0)
              for j, a in enumerate(arrays)]
    return arrays, traces


def calculate(values, parameters=None, *, dt=.001, t0=.1375, reference=1., centers=None, **kwargs):
    arrays, traces = inputs(values, dt, t0)
    return compute_display_gain(arrays, traces, [0.]*len(arrays) if centers is None else centers,
                                reference, parameters or GainParameters(), **kwargs)


def small_balance(mode='rms', **kwargs):
    return GainParameters(balance_mode=mode, minimum_valid_samples=1,
                          minimum_valid_fraction=.5, **kwargs)


class DisplayGainTests(unittest.TestCase):
    def test_all_25_design_vectors_against_runtime(self):
        vectors = json.loads((Path(__file__).resolve().parents[1]/
                              'docs/implementation/gain/acceptance_vectors.json').read_text(encoding='utf-8'))['vectors']
        self.assertEqual(len(vectors), 25)
        for vector in vectors:
            kind = vector['kind']
            with self.subTest(vector=vector['id']):
                if kind == 'fixed':
                    result = calculate([vector['input']], fixed_factor=vector['factor'])
                    np.testing.assert_allclose(np.asarray(vector['input'])*result.multipliers[0], vector['expected'])
                elif kind == 'db':
                    self.assertAlmostEqual(db_to_factor(vector['db']), vector['expected_factor'])
                    self.assertAlmostEqual(factor_to_db(vector['expected_factor']), vector['db'])
                elif kind == 'statistics':
                    for name, mode in [('rms', 'rms'), ('mean_abs', 'mean_abs'),
                                       ('peak', 'absolute_peak'), ('quantile', 'absolute_quantile')]:
                        parameters = GainParameters(balance_mode=mode, quantile_percent=vector['quantile_percent'],
                            minimum_valid_samples=vector['minimum_valid_samples'],
                            minimum_valid_fraction=vector['minimum_valid_fraction'])
                        result = calculate([vector['input']], parameters,
                                           masks=[np.array(vector['valid'], dtype=bool)])
                        actual = result.report['per_trace'][0]['statistic']
                        self.assertAlmostEqual(actual/vector['expected'][name], 1., places=12)
                elif kind == 'statistics_status':
                    kwargs = {'gate_seconds': (-1., 1.)} if vector.get('requested_gate_inside_loaded') is False else {}
                    parameters = GainParameters(balance_mode='rms', relative_floor=vector['relative_floor'],
                        minimum_valid_samples=vector['minimum_valid_samples'],
                        minimum_valid_fraction=vector['minimum_valid_fraction'], **kwargs)
                    result = calculate([vector['input']], parameters, reference=vector['reference'],
                                       masks=[np.array(vector['valid'], dtype=bool)])
                    self.assertEqual(result.report['per_trace'][0]['balance_status'], vector['expected_status'])
                    self.assertEqual(result.multipliers[0], 1.)
                elif kind in ('power', 'exponential', 'knots'):
                    times = vector.get('t', vector.get('times'))
                    arrays, traces = inputs([[1.] for _ in times])
                    traces = [replace(t, t0=time) for t, time in zip(traces, times)]
                    if kind == 'power':
                        parameters = GainParameters(curve_mode='power', anchor_mode='record_time',
                            anchor_seconds=vector['anchor'], power_exponent=vector['exponent'],
                            power_floor_seconds=vector['floor'], power_reference_seconds=vector['reference'])
                        expected = vector['expected_bounded']
                    elif kind == 'exponential':
                        parameters = GainParameters(curve_mode='exponential_db', anchor_mode='record_time',
                            anchor_seconds=vector['anchor'], rate_db_per_second=vector['rate_db_per_s'])
                        expected = vector['expected']
                    else:
                        parameters = GainParameters(curve_mode='knots_db', anchor_mode='record_time',
                            knots_db=tuple(tuple(pair) for pair in vector['knots']))
                        expected = vector['expected_factor']
                    result = compute_display_gain(arrays, traces, [0.]*len(times), 1., parameters,
                                                   record_time_compatible=True)
                    np.testing.assert_allclose([a[0] for a in result.multipliers], expected, rtol=1e-12, atol=1e-14)
                elif kind == 'combined':
                    fixed, balance, time = vector['factors']
                    parameters = small_balance('absolute_peak', target_level=balance,
                        curve_mode='knots_db', knots_db=((0., factor_to_db(time/10)+20.), (1., 40.)))
                    result = calculate([[1., 1.]], parameters, fixed_factor=fixed)
                    np.testing.assert_allclose(result.multipliers[0], vector['expected_gain'])
                    self.assertGreater(result.report['per_trace'][0]['gain_limited_samples'], 0)
                elif kind == 'native_time':
                    p = GainParameters(curve_mode='exponential_db', anchor_mode='record_time', rate_db_per_second=20.)
                    a, t = inputs([np.ones(max(vector['indices'])+1)], vector['dt'], vector['t0'])
                    result = compute_display_gain(a, t, [0.], 1., p, record_time_compatible=True)
                    actual_times = np.log10(result.multipliers[0][vector['indices']])
                    np.testing.assert_allclose(actual_times, vector['expected_times'], rtol=1e-12)
                elif kind == 'staged_limits':
                    p = small_balance('absolute_peak', target_level=vector['balance'],
                        curve_mode='knots_db', knots_db=((0., -40.), (1., -40.)))
                    result = calculate([[1., 1.]], p, fixed_factor=vector['fixed'])
                    np.testing.assert_allclose(result.multipliers[0], vector['expected_effective_product'])
                    self.assertEqual(result.report['per_trace'][0]['balance_status'], 'gain_limited')
                else:
                    self.fail(f'Unimplemented runtime assertion for vector {vector["id"]}')

    def test_default_identity_and_fixed_pre_gain_reference(self):
        raw = np.array([-3., 0., 4.])
        identity = calculate([raw], reference=2.)
        doubled = calculate([raw], reference=2., fixed_factor=2.)
        np.testing.assert_array_equal(raw*identity.multipliers[0]/2, raw/2)
        np.testing.assert_array_equal(raw*doubled.multipliers[0]/2, raw)
        self.assertEqual(identity.report['reference']['value'], doubled.report['reference']['value'])
        self.assertFalse(doubled.report['reference']['recomputed_after_gain'])

    def test_balance_accepts_the_full_680_trace_overview(self):
        source = np.array([-2., 0., 2.])
        result = calculate([source] * 680, small_balance('absolute_peak'))
        self.assertEqual(len(result.multipliers), 680)
        np.testing.assert_allclose(result.multipliers, .5)
        np.testing.assert_array_equal(source, [-2., 0., 2.])

    def test_db_endpoints_and_negative_db_attenuation(self):
        for value in (.1, .5, 1., 2., 20.):
            self.assertAlmostEqual(db_to_factor(factor_to_db(value)), value)
        self.assertAlmostEqual(db_to_factor(-6.020599913279624), .5)
        for value in (0, -1, float('nan'), float('inf'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                factor_to_db(value)
        for value in (float('nan'), True, -21, 27):
            with self.subTest(db=value), self.assertRaises(ValueError):
                db_to_factor(value)

    def test_separate_trace_balancing_changes_relative_amplitude(self):
        x = np.array([-1., 0., 1., 2.])
        common = calculate([x, 2*x])
        self.assertEqual(common.multipliers, (1., 1.))
        balanced = calculate([x, 2*x], small_balance())
        np.testing.assert_allclose(x*balanced.multipliers[0], 2*x*balanced.multipliers[1])
        self.assertEqual(balanced.report['amplitude_state'], 'relative_normalized')
        self.assertFalse(balanced.report['AVO_verified'])

    def test_selected_dc_center_not_signed_mean_or_extra_demean(self):
        x = [3., 4.]
        original = calculate([x], small_balance('mean_abs'))
        centered = calculate([x], small_balance('mean_abs'), centers=[3.5])
        self.assertEqual(original.report['per_trace'][0]['statistic'], 3.5)
        self.assertEqual(centered.report['per_trace'][0]['statistic'], .5)
        self.assertEqual(centered.report['per_trace'][0]['dc_center'], 3.5)

    def test_masked_spike_and_nan_inf_do_not_become_real_zeros(self):
        values = np.array([0., 2., 9999., np.nan, np.inf, -np.inf])
        result = calculate([values], small_balance(), masks=[np.array([1,1,0,1,1,1], dtype=bool)])
        detail = result.report['per_trace'][0]
        self.assertEqual(detail['valid_count'], 2)
        self.assertEqual(detail['balance_status'], 'insufficient_valid')
        enough = calculate([values], replace(small_balance(), minimum_valid_fraction=.3),
                           masks=[np.array([1,1,0,1,1,1], dtype=bool)])
        self.assertAlmostEqual(enough.report['per_trace'][0]['statistic'], np.sqrt(2))
        self.assertEqual(enough.report['per_trace'][0]['invalid_or_masked_count'], 4)
        np.testing.assert_array_equal(values, [0.,2.,9999.,np.nan,np.inf,-np.inf])

    def test_numpy_mask_and_explicit_validity_intersect_without_mutation(self):
        values = np.ma.array([2., 2., 9999., 9999.], mask=[0,0,1,0])
        arrays, traces = inputs([[1.,1.,1.,1.]])
        arrays[0] = values
        result = compute_display_gain(arrays, traces, [0.], 1., small_balance(),
                                      masks=[np.array([1,1,1,0], dtype=bool)])
        self.assertEqual(result.report['per_trace'][0]['statistic'], 2.)
        np.testing.assert_array_equal(values.mask, [0,0,1,0])

    def test_half_open_native_gate_with_nonzero_t0_and_real_zeros(self):
        p = small_balance('mean_abs', gate_seconds=(.3375, .5375))
        result = calculate([np.arange(1000.)], p, dt=.001, t0=.1375)
        detail = result.report['per_trace'][0]
        self.assertEqual((detail['sample_start'], detail['sample_stop']), (200,400))
        self.assertEqual(detail['valid_count'], 200)
        self.assertAlmostEqual(detail['statistic'], np.mean(np.arange(200.,400.)))

    def test_fractional_gate_uses_sample_centers(self):
        p = small_balance('absolute_peak', gate_seconds=(.1002,.4002))
        result = calculate([np.arange(1000.)], p, t0=0.)
        detail = result.report['per_trace'][0]
        self.assertEqual((detail['sample_start'], detail['sample_stop']), (101,401))
        self.assertEqual(detail['statistic'], 400.)

    def test_gate_outside_loaded_has_priority_over_zero_and_validity(self):
        for gate in ((-1., .2), (.2, 100.), (-10.,-5.), (20.,30.)):
            p = small_balance(gate_seconds=gate)
            result = calculate([[0.,0.]], p, masks=[np.array([False, False])])
            detail = result.report['per_trace'][0]
            self.assertEqual(detail['balance_status'], 'insufficient_loaded_coverage')
            self.assertEqual(result.multipliers[0], 1.)
            self.assertGreaterEqual(detail['invalid_or_masked_count'], 0)

    def test_short_zero_trace_classifies_insufficient_before_unscalable(self):
        result = calculate([[0.,0.]], GainParameters(balance_mode='rms'))
        self.assertEqual(result.report['per_trace'][0]['balance_status'], 'insufficient_valid')
        full = calculate([np.zeros(32)], GainParameters(balance_mode='rms'))
        self.assertEqual(full.report['per_trace'][0]['balance_status'], 'unscalable')
        self.assertEqual(full.multipliers[0], 1.)

    def test_balance_floor_and_capping_remain_distinct(self):
        p = small_balance('absolute_peak')
        tiny = calculate([[1e-8,1e-8]], p)
        small = calculate([[1e-5,1e-5]], p)
        self.assertEqual(tiny.report['per_trace'][0]['balance_status'], 'unscalable')
        self.assertEqual(tiny.multipliers[0], 1.)
        self.assertEqual(small.report['per_trace'][0]['balance_status'], 'gain_limited')
        self.assertAlmostEqual(small.multipliers[0], GAIN_MAX)
        self.assertAlmostEqual(small.report['per_trace'][0]['balance_factor_nominal'], 1e5)

    def test_absolute_floor_uses_same_units_and_reference_floor(self):
        p = small_balance(absolute_floor=.5, relative_floor=.1)
        result = calculate([[1.,1.]], p, reference=20.)
        self.assertEqual(result.report['per_trace'][0]['statistic_floor'], 2.)
        self.assertEqual(result.report['per_trace'][0]['balance_status'], 'unscalable')

    def test_trace_anchor_is_native_trace_start_not_array_or_viewport_time(self):
        p = GainParameters(curve_mode='exponential_db', rate_db_per_second=20.)
        a = calculate([np.ones(3)], p, dt=.5, t0=-10.)
        b = calculate([np.ones(3)], p, dt=.5, t0=100.)
        np.testing.assert_allclose(a.multipliers[0], [1.,np.sqrt(10),10.])
        np.testing.assert_array_equal(a.multipliers[0], b.multipliers[0])

    def test_record_anchor_requires_explicit_compatibility(self):
        p = GainParameters(curve_mode='exponential_db', anchor_mode='record_time',
                           anchor_seconds=.5, rate_db_per_second=20.)
        with self.assertRaisesRegex(ValueError, 'uyumluluğu'):
            calculate([np.ones(3)], p)
        result = calculate([np.ones(3)], p, dt=1., t0=-.5, record_time_compatible=True)
        np.testing.assert_allclose(result.multipliers[0], [.1,1.,10.])

    def test_power_floor_positive_negative_fractional_exponents_and_counts(self):
        p = GainParameters(curve_mode='power', power_exponent=.5, power_floor_seconds=.01)
        result = calculate([np.ones(4)], p, dt=.5, t0=-2.)
        np.testing.assert_allclose(result.multipliers[0], [.1,np.sqrt(.5),1.,np.sqrt(1.5)])
        self.assertEqual(result.report['per_trace'][0]['time_curve']['floor_samples'], 1)
        inverse = calculate([np.ones(4)], replace(p,power_exponent=-.5), dt=.5)
        np.testing.assert_allclose(inverse.multipliers[0], [10.,np.sqrt(2),1.,1/np.sqrt(1.5)])

    def test_knots_db_interpolation_is_geometric_in_amplitude_and_holds_edges(self):
        p = GainParameters(curve_mode='knots_db', knots_db=((0.,0.),(2.,20.)),
                           anchor_mode='record_time')
        result = calculate([np.ones(5)], p, dt=1.,t0=-1.,record_time_compatible=True)
        np.testing.assert_allclose(result.multipliers[0], [1.,1.,np.sqrt(10),10.,10.])
        self.assertNotAlmostEqual(result.multipliers[0][2], 5.5)

    def test_time_limit_and_compound_limits_count_separately_from_display_clip(self):
        p = GainParameters(curve_mode='exponential_db',rate_db_per_second=100.)
        result = calculate([np.ones(4)],p,dt=1.,fixed_factor=20.)
        detail = result.report['per_trace'][0]
        np.testing.assert_allclose(result.multipliers[0],[20.,1000.,1000.,1000.])
        self.assertEqual(detail['time_curve']['limited_samples'],3)
        self.assertEqual(detail['gain_limited_samples'],3)
        self.assertEqual(result.report['display_clip'],'renderer_owned_separate_from_gain_limiter')

    def test_finite_huge_logs_are_capped_before_exp_but_nonfinite_math_rejected(self):
        p = GainParameters(curve_mode='exponential_db',rate_db_per_second=1e300)
        result = calculate([np.ones(3)],p,dt=1.)
        np.testing.assert_allclose(result.multipliers[0],[1.,1000.,1000.])
        with self.assertRaisesRegex(ValueError,'dB/zaman'):
            calculate([np.ones(3)],replace(p,rate_db_per_second=1e308),dt=10.)
        with self.assertRaisesRegex(ValueError,'log'):
            calculate([np.ones(3)],GainParameters(curve_mode='power',power_exponent=1e308),dt=10.)

    def test_stable_statistics_and_sample_multiply_overflow_atomic_rejection(self):
        values = np.array([1e300,-1e300])
        result = calculate([values],small_balance())
        self.assertEqual(result.report['per_trace'][0]['statistic'],1e300)
        self.assertGreater(result.multipliers[0],0)
        before = values.copy()
        with self.assertRaisesRegex(ValueError,'Örnek × gain'):
            calculate([[1e308,-1e308]],fixed_factor=20.)
        np.testing.assert_array_equal(values,before)

    def test_dc_overflow_is_not_silently_classified_as_invalid(self):
        with self.assertRaisesRegex(ValueError,'DC çıkarımı'):
            calculate([[1e308]],centers=[-1e308])

    def test_unrepresentable_nominal_coefficient_keeps_finite_log_and_effective(self):
        p = small_balance('absolute_peak',target_level=1e300,relative_floor=0.)
        result = calculate([[1e-300,1e-300]],p,reference=1e300)
        detail = result.report['per_trace'][0]
        self.assertIsNone(detail['balance_factor_nominal'])
        self.assertTrue(np.isfinite(detail['balance_log_gain_nominal']))
        self.assertAlmostEqual(result.multipliers[0],1000.)
        json.dumps(result.report,allow_nan=False)

    def test_reference_missing_nonpositive_or_nonfinite_blocks_before_trace_status(self):
        for reference in (None,0.,-1.,np.nan,np.inf,True):
            with self.subTest(reference=reference),self.assertRaises(ValueError):
                calculate([[0.]],small_balance(),reference=reference)
        # Curve-only identity has no requirement to fabricate a common R.
        result=calculate([[0.,0.]],GainParameters(curve_mode='power'),reference=None)
        self.assertIsNone(result.report['reference']['value'])

    def test_parameters_reject_bools_nans_nonpositive_limits_and_mutable_nested_state(self):
        fields = ['target_level','quantile_percent','minimum_valid_fraction','absolute_floor',
                  'relative_floor','anchor_seconds','power_exponent','power_floor_seconds',
                  'power_reference_seconds','rate_db_per_second']
        for field in fields:
            for value in (True,np.bool_(False),np.nan,np.inf,'1'):
                with self.subTest(field=field,value=value),self.assertRaises(ValueError):
                    validate_gain_parameters(replace(GainParameters(),**{field:value}))
        bad = [dict(target_level=0),dict(quantile_percent=0),dict(quantile_percent=101),
               dict(minimum_valid_samples=True),dict(minimum_valid_samples=1.5),
               dict(minimum_valid_samples=0),dict(minimum_valid_samples=MAX_SAMPLES+1),
               dict(minimum_valid_fraction=0),dict(minimum_valid_fraction=1.1),
               dict(absolute_floor=-1),dict(relative_floor=-1),dict(power_floor_seconds=0),
               dict(power_floor_seconds=2,power_reference_seconds=1),dict(balance_mode='agc'),
               dict(curve_mode='unknown'),dict(anchor_mode='viewport'),
               dict(gate_seconds=(1.,1.)),dict(gate_seconds=(2.,1.)),
               dict(gate_seconds=[0.,1.]),dict(gate_seconds=(True,1.)),
               dict(knots_db=((0.,0.),(0.,10.))),dict(knots_db=((1.,0.),(0.,10.))),
               dict(knots_db=((0.,0.),)),dict(knots_db=((0.,0.),(1.,np.inf))),
               dict(knots_db=([0.,0.],[1.,0.])),dict(knots_db=((0.,0.),(True,10.)))]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                validate_gain_parameters(replace(GainParameters(),**kwargs))

    def test_native_timing_header_and_unresolvable_float_clock_rejected(self):
        arrays,traces=inputs([np.ones(5)])
        for kwargs in (dict(dt=0),dict(dt=-1),dict(dt=True),dict(dt=np.nan),
                       dict(t0=np.inf),dict(t0=True),dict(t0=1e20,dt=.001),
                       dict(t0=1e308,dt=1e308),dict(nsamples=4),dict(nsamples=True)):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                compute_display_gain(arrays,[replace(traces[0],**kwargs)],[0.],1.,GainParameters())

    def test_mixed_channel_sets_or_types_not_balanced_together(self):
        arrays,traces=inputs([[1.,2.],[1.,2.]])
        for change in (dict(channel_set=2),dict(channel_type=2)):
            with self.subTest(change=change),self.assertRaisesRegex(ValueError,'kanal'):
                compute_display_gain(arrays,[traces[0],replace(traces[1],**change)],[0.,0.],1.,small_balance())

    def test_group_references_require_complete_keys_and_keep_unknown_group_neutral(self):
        arrays, traces = inputs([[2., -2.], [0., 0.]])
        traces = [replace(traces[0], scan_type=1), replace(traces[1], scan_type=2)]
        refs = {(1, 1, 1): 8., (2, 1, 1): None}
        result = compute_display_gain(arrays, traces, [0., 0.], None, small_balance(),
                                      group_references=refs)
        np.testing.assert_allclose(result.multipliers, (4., 1.))
        self.assertEqual(result.report['per_trace'][1]['balance_status'], 'reference_unavailable')
        with self.assertRaisesRegex(ValueError, 'eşleşmiyor'):
            compute_display_gain(arrays, traces, [0., 0.], None, small_balance(),
                                 group_references={(1, 1, 1): 8.})

    def test_resource_and_shape_budgets_preflight(self):
        for values in ([[1.] for _ in range(MAX_TRACES+1)],[np.ones(MAX_SAMPLES+1)],[[]]):
            with self.assertRaises(ValueError):
                calculate(values)
        with self.assertRaises(ValueError):
            validate_gain_parameters(GainParameters(knots_db=tuple((float(i),0.) for i in range(MAX_KNOTS+1))))
        arrays,traces=inputs([[1.,2.]])
        for samples in ([np.ones((1,2))],[np.array([1+2j])],[np.array([True,False])]):
            with self.assertRaises(ValueError):
                compute_display_gain(samples,traces,[0.],1.,GainParameters())
        for masks in ([np.array([1,1])],[np.array([True])],[],[None]):
            with self.assertRaises(ValueError):
                compute_display_gain(arrays,traces,[0.],1.,GainParameters(),masks=masks)
        with self.assertRaises(ValueError):
            compute_display_gain(arrays,[],[0.],1.,GainParameters())
        with self.assertRaises(ValueError):
            compute_display_gain(arrays,traces,[False],1.,GainParameters())

    def test_coefficients_readonly_report_json_safe_and_buffers_identical(self):
        values=np.array([-3.,0.,4.,np.nan])
        before=hashlib.sha256(values.tobytes()).hexdigest()
        p=GainParameters(curve_mode='exponential_db',rate_db_per_second=20.)
        result=calculate([values],p,dt=.5)
        self.assertFalse(result.multipliers[0].flags.writeable)
        with self.assertRaises(ValueError):
            result.multipliers[0][0]=2.
        self.assertEqual(before,hashlib.sha256(values.tobytes()).hexdigest())
        json.dumps(result.report,allow_nan=False)
        self.assertEqual(result.report['algorithm_version'],ALGORITHM_VERSION)
        self.assertFalse(result.report['processing_input'])
        self.assertEqual(result.report['mask_scope'],'finite_only_no_exclusion_engine')

    def test_time_gain_preserves_indices_sign_and_zeros_but_can_change_spectrum(self):
        n=256
        x=np.sin(2*np.pi*16*np.arange(n)/n)
        x[80:84]=0.
        p=GainParameters(curve_mode='exponential_db',rate_db_per_second=20.)
        result=calculate([x],p,dt=1/n)
        y=x*result.multipliers[0]
        np.testing.assert_array_equal(np.sign(y),np.sign(x))
        np.testing.assert_array_equal(np.flatnonzero(y==0),np.flatnonzero(x==0))
        impulse=np.zeros(n);impulse[73]=-2.
        gained=impulse*result.multipliers[0]
        self.assertEqual(np.flatnonzero(gained)[0],73)
        raw_spec=np.abs(np.fft.rfft(x));shown_spec=np.abs(np.fft.rfft(y))
        self.assertGreater(np.linalg.norm(raw_spec/raw_spec.max()-shown_spec/shown_spec.max()),.01)
        self.assertFalse(result.report['time_curve_preserves_spectrum_or_phase'])

    def test_same_native_grid_has_same_curve_despite_trace_number_or_loaded_scope(self):
        p=GainParameters(curve_mode='power',power_exponent=1.)
        short=calculate([np.ones(100)],p)
        long=calculate([np.ones(200)],p)
        np.testing.assert_array_equal(short.multipliers[0],long.multipliers[0][:100])
        self.assertEqual(short.report['per_trace'][0]['sample_start'],0)

    def test_loaded_truncation_is_reported_without_full_record_claim(self):
        arrays,traces=inputs([np.ones(50)],nsamples=1000)
        result=compute_display_gain(arrays,traces,[0.],1.,small_balance())
        detail=result.report['per_trace'][0]
        self.assertTrue(detail['loaded_scope_truncated'])
        self.assertEqual(detail['header_sample_count'],1000)
        self.assertEqual(detail['requested_native_count'],50)

    def test_numpy_numeric_parameters_report_canonical_json(self):
        p=replace(small_balance(),target_level=np.float32(.5),minimum_valid_samples=np.int32(1),
                        gate_seconds=(np.float64(.1375),np.float64(.1395)),
                        knots_db=((np.float32(0),np.float32(0)),(np.float32(1),np.float32(0))))
        result=calculate([[1.,2.]],p)
        json.dumps(result.report,allow_nan=False)
        self.assertIsInstance(result.report['parameters']['minimum_valid_samples'],int)
        self.assertIsInstance(result.report['parameters']['target_level'],float)


if __name__=='__main__':
    unittest.main()
