"""SEG-D Rev 3 demux sample words, before DSM or physical calibration.

SEG-D Rev 3.0/3.1 sections 6.1 and 8.1 define the word and group layouts.
Only the sample payload follows the codec endianness. Header words stay big endian.
"""
import numpy as np


def payload_bytes(samples, sample_format):
    group = sample_format.get('samples_per_group', 1)
    width = sample_format.get('bytes_per_group', sample_format.get('bytes_per_sample'))
    return ((samples + group - 1) // group) * width


def decode_samples(raw, samples, sample_format):
    encoding = sample_format.get('encoding', 'numpy')
    if encoding == 'numpy':
        return np.frombuffer(raw, dtype=sample_format['numpy_dtype']).astype(np.float64)
    if encoding == 'signed24':
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        if sample_format['sample_endian'] == 'little':
            octets = octets[:, ::-1]
        word = (octets[:, 0] << 16) | (octets[:, 1] << 8) | octets[:, 2]
        return ((word ^ 0x800000) - 0x800000).astype(np.float64)
    if encoding == 'binary_group4':
        groups = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 10)
        exponents = np.stack((groups[:, 0] >> 4, groups[:, 0] & 15,
                              groups[:, 1] >> 4, groups[:, 1] & 15), axis=1)
        words = np.frombuffer(groups[:, 2:].tobytes(), dtype='>u2')
        fraction = signed_fraction(words, 15, ones_complement=True)
        return np.ldexp(fraction, exponents.ravel().astype(np.int32) - 15)[:samples].copy()

    words = np.frombuffer(raw, dtype=sample_format['numpy_dtype'])
    bits = sample_format['fraction_bits']
    exponent = ((words >> bits) & ((1 << sample_format['exponent_bits']) - 1)).astype(np.int32)
    exponent -= sample_format.get('exponent_bias', 0)
    fraction = signed_fraction(words, bits, ones_complement=encoding == 'quaternary',
                               sign_bit=words.dtype.itemsize * 8 - 1)
    return np.ldexp(fraction, exponent * sample_format['exponent_base_log2'] - bits)


def signed_fraction(words, bits, *, ones_complement, sign_bit=None):
    magnitude_mask = (1 << bits) - 1
    magnitude = (words & magnitude_mask).astype(np.float64)
    negative = (words >> (bits if sign_bit is None else sign_bit)) != 0
    if ones_complement:
        return np.where(negative, magnitude - magnitude_mask, magnitude)
    return np.where(negative, -magnitude, magnitude)
