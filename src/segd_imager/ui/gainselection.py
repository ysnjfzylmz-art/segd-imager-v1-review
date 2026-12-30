"""Desktop single-method policy; numerical gain primitives stay independent."""
from segd_imager.render.gain import factor_to_db, validate_gain_parameters

BALANCE_METHODS = ('rms', 'mean_abs', 'absolute_peak', 'absolute_quantile')
CURVE_METHODS = ('power', 'exponential_db', 'knots_db')
AGC_METHODS = ('agc_rms', 'agc_mean_abs')
METHODS = (
    ('Off', 'off'), ('Fixed / Static Gain', 'fixed'),
    ('RMS Trace Balancing', 'rms'), ('Mean Absolute Trace Balancing', 'mean_abs'),
    ('Absolute Peak Trace Balancing', 'absolute_peak'),
    ('Absolute Quantile Trace Balancing', 'absolute_quantile'),
    ('Power Law', 'power'), ('Exponential', 'exponential_db'),
    ('User-Defined Curve', 'knots_db'), ('Per-Trace P98 (Legacy)', 'legacy_trace'),
    ('RMS AGC', 'agc_rms'),
    ('Mean Absolute AGC', 'agc_mean_abs'),
)
LABELS = dict((key, label) for label, key in METHODS)


def validate_selection(parameters, fixed_factor=1., method=None):
    validate_gain_parameters(parameters)
    factor_to_db(fixed_factor)
    balance, curve, agc = parameters.balance_mode, parameters.curve_mode, parameters.agc_mode
    if balance != 'off' and curve != 'off':
        raise ValueError('Aynı anda yalnız bir Gain yöntemi uygulanabilir; dengeleme ve zaman eğrisi birlikte seçilemez.')
    inferred = next((m for m in (balance, curve, 'agc_' + agc if agc != 'off' else 'off') if m != 'off'),
                    'fixed' if fixed_factor != 1. else 'off')
    method = inferred if method is None else method
    if method not in LABELS:
        raise ValueError('Bilinmeyen Gain yöntemi.')
    if method != 'fixed' and fixed_factor != 1.:
        raise ValueError('Seçili yönteme ayrıca Fixed Gain eklenemez; sabit çarpan 1× olmalıdır.')
    expected_balance = method if method in BALANCE_METHODS else 'off'
    expected_curve = method if method in CURVE_METHODS else 'off'
    expected_agc = method.removeprefix('agc_') if method in AGC_METHODS else 'off'
    if (balance, curve, agc) != (expected_balance, expected_curve, expected_agc):
        raise ValueError('Gain yöntemi ile etkin parametreler uyuşmuyor; önceki görünüm korundu.')
    return method
