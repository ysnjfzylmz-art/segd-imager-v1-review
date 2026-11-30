import unittest
import numpy as np
from segd_imager.render.display import bandpass_display,cosine_response,density_column,density_palette


class DisplayTests(unittest.TestCase):
    def test_two_tone_phase_and_amplitude(self):
        t=np.arange(8000)*.001
        source=100+np.sin(2*np.pi*60*t)+10*np.sin(2*np.pi*2*t)
        before=source.copy()
        y=bandpass_display(source,.001).values
        # Interior regression against independent analytic sin/cos/DC bases.
        keep=slice(1000,-1000)
        design=np.column_stack([np.sin(2*np.pi*60*t[keep]),np.cos(2*np.pi*60*t[keep]),
                                np.sin(2*np.pi*2*t[keep]),np.ones(len(t[keep]))])
        coeff=np.linalg.lstsq(design,y[keep],rcond=None)[0]
        self.assertAlmostEqual(coeff[0],1.,places=4)
        self.assertLess(abs(coeff[1]),1e-4)
        self.assertLess(abs(coeff[2]),1e-3)
        np.testing.assert_array_equal(source,before)
        self.assertFalse(y.flags.writeable)

    def test_impulse_no_shift_or_polarity_inversion(self):
        source=np.zeros(4001)
        source[2000]=1.
        y=bandpass_display(source,.001).values
        self.assertEqual(int(np.argmax(y)),2000)
        self.assertGreater(y[2000],0)
        np.testing.assert_allclose(y[1800:2000],y[2001:2201][::-1],atol=1e-12)
        negative=bandpass_display(-source,.001).values
        np.testing.assert_allclose(negative,-y,atol=1e-12)

    def test_dc_gaps_short_and_invalid_parameters(self):
        np.testing.assert_allclose(bandpass_display(np.ones(2000)*113,.001).values,0,atol=1e-13)
        short=bandpass_display(np.ones(20),.001)
        self.assertTrue(np.isnan(short.values).all())
        self.assertEqual(short.skipped_samples,20)
        a=np.r_[np.ones(1000),np.nan,np.ones(1000)*2]
        result=bandpass_display(a,.001)
        self.assertEqual(result.applied_segments,2)
        self.assertTrue(np.isnan(result.values[1000]))
        np.testing.assert_allclose(result.values[:1000],0,atol=1e-13)
        for dt,band in ((.01,(10,15,180,240)),(.001,(20,10,180,240)),(.001,(10,10.01,180,240))):
            with self.assertRaises(ValueError):
                bandpass_display(a,dt,band)

    def test_transfer_corners_and_density_area_missing(self):
        h=cosine_response(np.array([0,10,12.5,15,60,180,210,240,500.]),(10,15,180,240))
        np.testing.assert_allclose(h,[0,0,.5,1,1,1,.5,0,0],atol=1e-15)
        np.testing.assert_allclose(density_column(np.array([2.,-2.,4.,-4.]),0,1,(-.5,3.5),2),[4,-4])
        a=density_column(np.array([1.,np.nan,3.,3.]),0,1,(-.5,3.5),2)
        self.assertTrue(np.isnan(a[0]))
        self.assertTrue(np.isnan(a).all())

    def test_zoomed_density_is_continuous_and_keeps_invalid_samples(self):
        zoomed = density_column(np.array([-1., 1.]), 0., 1., (-.5, 1.5), 8)
        np.testing.assert_allclose(zoomed, [-1., -1., -.75, -.25, .25, .75, 1., 1.])
        gap = density_column(np.array([-1., np.nan, 1.]), 0., 1., (-.5, 2.5), 12)
        self.assertTrue(np.isnan(gap[2:10]).all())
        gray = density_palette('gray')
        self.assertGreater(gray[0, 0], gray[255, 0])
        self.assertGreater(gray[255, 0], gray[510, 0])
        self.assertFalse(np.array_equal(gray[255], gray[511]))
