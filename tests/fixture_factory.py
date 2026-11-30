"""Synthetic SEG-D builder independent of the runtime schema/decoder.

Literal offsets transcribed from SEG 2.0 (December 1996) and SEG 2.1
§§7.1–7.6/8.1–8.7 and
SEG 3.0/3.1 §§7.1–7.3,7.15–7.17/8.1–8.3,8.16–8.18.
This is a controlled byte fixture, NOT recorder or field verification.
"""
import struct


def packed(number, width):
    return bytes.fromhex(f'{number:0{width*2}d}')


def record(revision='3.1', code='8058', ffid=1, channels=3,
           values=(0., 1., -2., 3.5, -1., 0.), scans=1, dt_us=2000,
           t0_us=0, trailer=0, seismic=True):
    modern = revision.startswith('3.')
    major, minor = map(int, revision.split('.'))
    g1, g2, g3 = bytearray(32), bytearray(32), bytearray(32)
    g1[0:2] = packed(ffid, 2)
    g1[2:4] = bytes.fromhex(code)
    g1[11] = 0x20 if modern else 0x10
    g1[22] = dt_us*16//1000
    g1[27] = packed(scans, 1)[0]
    g1[28] = 1
    g2[10:12] = bytes([major, minor])
    if revision in ('2.0', '2.1'):
        g2[18] = 2  # R3/R2 §§7.2/8.2: General Header Block #2 identifier.
    # R3 §§7.2/8.2: Rev 2.0 GH2 bytes 20–32 are undefined. In particular,
    # the later record-set sequence field must not be populated/inferred.
    if revision != '2.0':
        g2[20:22] = (1).to_bytes(2, 'big')
    g2[12:16 if modern else 14] = trailer.to_bytes(4 if modern else 2, 'big')
    if modern:
        g2[31] = 2
        g3[29], g3[31] = 1, 3  # Relative time; no absolute timestamp claim.
    descriptors, traces = [], []
    for scan in range(1, scans+1):
        cs = bytearray(96 if modern else 32)
        cs[0] = packed(scan, 1)[0]
        if modern:
            cs[1:3] = (1).to_bytes(2, 'big')
            cs[3] = 0x10 if seismic else 0x20
            cs[4:8] = t0_us.to_bytes(4, 'big', signed=True)
            cs[8:12] = (t0_us+len(values)*dt_us).to_bytes(4, 'big', signed=True)
            cs[12:16] = len(values).to_bytes(4, 'big')
            cs[16:20] = struct.pack('>f', 1.)
            cs[20:23] = channels.to_bytes(3, 'big')
            cs[23:26] = dt_us.to_bytes(3, 'big')
            cs[26:28] = bytes([1, 1])
            cs[29] = 1
            cs[31], cs[63], cs[95] = 0x30, 0x31, 0x32
            cs[68:95] = b'Synthetic fixture'.ljust(27, b' ')
        else:
            cs[1] = 1
            cs[4:6] = ((len(values)*dt_us+1999)//2000).to_bytes(2, 'big')
            cs[8:10] = packed(channels, 2)
            cs[10] = 0x10 if seismic else 0x20
            cs[28] = 1
        descriptors.append(bytes(cs))
        for number in range(1, channels+1):
            th, ext = bytearray(20), bytearray(32)
            th[0:2] = packed(ffid, 2)
            th[2:4] = bytes([packed(scan, 1)[0], 1])
            th[4:6] = packed(number, 2)
            timing = round(t0_us * .256)
            th[6:9] = timing.to_bytes(3, 'big', signed=modern)
            th[9] = 1
            if modern:
                ext[24:28] = len(values).to_bytes(4, 'big')
                ext[31] = 0x40
            else:
                ext[7:10] = len(values).to_bytes(3, 'big')
            fmt = ('<' if code == '9058' else '>')+str(len(values))+'f'
            traces.append(bytes(th)+bytes(ext)+struct.pack(fmt, *values))
    headers = bytes(g1)+bytes(g2)+(bytes(g3) if modern else b'')+b''.join(descriptors)
    data = b''.join(traces)
    if modern:
        g3[8:16] = (len(headers)+len(data)+trailer*32).to_bytes(8, 'big')
        g3[16:24] = (len(headers)+len(data)).to_bytes(8, 'big')
        g3[24:28] = len(headers).to_bytes(4, 'big')
        headers = bytes(g1)+bytes(g2)+bytes(g3)+b''.join(descriptors)
    return headers+data+b'\0'*(trailer*32)


def aa_record(ffid=4557, channels=48, values=(0., 1., -2., 3.5, -1., 0.),
              skew=139, dt_us=1000, start_2ms=0):
    """Independent Rev1 no-extension fixture; explicit exclusive-end Aa policy.

    R5 1994 pp6–13/17–22. Low nibble of CSD byte29 is deliberately nonzero:
    it is undefined in Rev1 and must never be parsed as Rev2.1 THE.
    """
    if len(values)*dt_us % 2000:
        raise ValueError('Fixture duration must have an exact 2ms endpoint')
    g1, g2 = bytearray(32), bytearray(32)
    g1[:4] = packed(ffid, 2)+bytes.fromhex('8058')
    g1[11], g1[22] = 0x10, dt_us*16//1000
    g1[25:32] = bytes([0x8f, 0xff, 1, 2, 0, 0, 4])
    g2[10:12] = bytes([1,0])
    end_ms = start_2ms*2+len(values)*dt_us//1000
    g2[14:17] = end_ms.to_bytes(3, 'big')
    descriptors = []
    for cs_id, count, kind in ((1, channels, 0x10), (2, 0, 0x70)):
        cs = bytearray(32)
        cs[:2] = bytes([1, cs_id])
        cs[2:4] = start_2ms.to_bytes(2,'big')
        cs[4:6] = (end_ms//2).to_bytes(2, 'big')
        cs[8:10] = packed(count, 2)
        cs[10], cs[11], cs[28], cs[29] = kind, 3, 0x0f, 1
        descriptors.append(bytes(cs))
    navigation = b'Ship,synthetic,Gun,synthetic\r\n'.ljust(128,b'\0')
    traces = []
    for number in range(1, channels+1):
        th = bytearray(20)
        th[:6] = packed(ffid,2)+bytes([1,1])+packed(number,2)
        th[6:9] = (start_2ms*2*256).to_bytes(3,'big')
        th[10] = skew
        traces.append(bytes(th)+struct.pack('>'+str(len(values))+'f',*values))
    return bytes(g1)+bytes(g2)+b''.join(descriptors)+navigation+b''.join(traces)


REV3_OPTIONAL_SAMPLES = (0., 1., -2., 3.5, -1., 0.)
REV3_OPTIONAL_TIME_ZERO = 1_234_567_890_000_000


def rev3_optional_record(*, revision='3.0', timestamp=True, time_zero=REV3_OPTIONAL_TIME_ZERO, timestamps=None,
                         expanded=False, trace_edits=None, t0_us=0, first_word=0,
                         extra_trace_blocks=0):
    """Place independently encoded blocks at SEG-D 3.0 §§5.1, 8.2–8.3, 8.16–8.20 offsets."""
    if timestamps is None:
        timestamps = (time_zero - 375, time_zero + 1125)
    if trace_edits is None:
        trace_edits = (0,) * len(timestamps)
    base = record(revision, channels=len(timestamps), values=REV3_OPTIONAL_SAMPLES, t0_us=t0_us)
    gh = bytearray(base[:96])
    gh[:2] = b'\xff\xff'
    gh[32:35] = (120_345).to_bytes(3, 'big')
    gh[22] = 0xff
    gh[56:59] = (2000).to_bytes(3, 'big')
    gh[64:72] = time_zero.to_bytes(8, 'big', signed=True)
    gh[93] = int(time_zero == 0)
    general = b'Synthetic survey'.ljust(31, b' ') + b'\x11'
    general += b'Synthetic client'.ljust(31, b' ') + b'\x12'
    if expanded:
        # Two required GH blocks plus 23 optional blocks give EGH=25.
        general += b''.join(bytes(31) + bytes([code]) for code in range(0xb0, 0xc5))
        gh[11] = 0xf0
        gh[54:56] = (25).to_bytes(2, 'big')
    else:
        gh[11] = 0x40
    gh[30] = 1  # One opaque manufacturer Extended Header after the CSD.
    cs = bytearray(base[96:192])
    cs[27] = (4 if timestamp else 3) + extra_trace_blocks
    if timestamp:
        cs[4:12] = bytes(8)  # TF/TE zero even though NS > 0 (§8.16).
    traces = bytearray()
    stride = 52 + 4 * len(REV3_OPTIONAL_SAMPLES)
    for i, (stamp, edit_code) in enumerate(zip(timestamps, trace_edits, strict=True)):
        start = 192 + i * stride
        th = bytearray(base[start:start+52])
        th[9] = cs[27]
        th[11] = edit_code
        th[:2] = b'\xff\xff'
        th[17:20] = gh[32:35]
        if timestamp:
            th[6:9] = first_word.to_bytes(3, 'big', signed=True)
        # Extended trace-number path, with short field explicitly disabled.
        th[4:6] = b'\xff\xff'
        th[41:44] = (i + 1).to_bytes(3, 'big')
        # A misleading timestamp-like payload in a user block must remain opaque.
        traces += th + (time_zero + 999_999).to_bytes(8, 'big', signed=True) + bytes(23) + b'\xd6'
        if timestamp:
            traces += stamp.to_bytes(8, 'big', signed=True) + bytes(23) + b'\x42'
        traces += bytes(31) + b'\xb8'
        traces += (bytes(31) + b'\xb9') * extra_trace_blocks
        values = (0.,) * len(REV3_OPTIONAL_SAMPLES) if edit_code else tuple(v * (i + 1) for v in REV3_OPTIONAL_SAMPLES)
        traces += struct.pack('>6f', *values)
    header_size = len(gh) + len(general) + len(cs) + 32
    gh[72:88] = (header_size + len(traces)).to_bytes(8, 'big') * 2
    gh[88:92] = header_size.to_bytes(4, 'big')
    return bytes(gh) + general + cs + bytes(32) + traces


# Literal words and independent numeric expectations from both editions' §6.1.
REV3_CODEC_WORDS = {
    '8015': ('120f 4000 bfff 0000 0001', (1., -2., 0., 1.)),
    '8022': ('18 97 2f ff', (2., -2., 15., 0.)),
    '8024': ('1800 97ff 2001 ffff', (2., -2., 1/256, 0.)),
    '8036': ('800000 7fffff ffffff 000001', (-8388608, 8388607, -1, 1)),
    '8038': ('80000000 7fffffff ffffffff 00000001', (-2147483648, 2147483647, -1, 1)),
    '8042': ('30 b0 6f 00', (8., -8., 1920., 0.)),
    '8044': ('3000 b000 6001 0000', (8., -8., .5, 0.)),
    '8048': ('41800000 c1800000 40800000 00000000', (8., -8., .5, 0.)),
    '8058': ('3f800000 c0200000 00000000 3f000000', (1., -2.5, 0., .5)),
    '8080': ('3ff0000000000001 c004000000000000 0000000000000000 3fe0000000000000',
             (1.0000000000000002, -2.5, 0., .5)),
    '9036': ('000080 ffff7f ffffff 010000', (-8388608, 8388607, -1, 1)),
    '9038': ('00000080 ffffff7f ffffffff 01000000', (-2147483648, 2147483647, -1, 1)),
    '9058': ('0000803f 000020c0 00000000 0000003f', (1., -2.5, 0., .5)),
    '9080': ('010000000000f03f 00000000000004c0 0000000000000000 000000000000e03f',
             (1.0000000000000002, -2.5, 0., .5)),
}


def rev3_codec_record(revision, code):
    words, expected = REV3_CODEC_WORDS[code]
    data = bytes.fromhex(words)
    raw = bytearray(record(revision, code, channels=1, values=(0.,) * len(expected))[:244])
    size = len(raw) + len(data)
    raw[72:88] = size.to_bytes(8, 'big') * 2
    return bytes(raw) + data


def sensor_qc_record(revision):
    """Synthetic SEG-D 3.x §8.19 statuses, including absent and ambiguous blocks."""
    base = record(revision, channels=5)
    head = bytearray(base[:192])
    head[16] = 0x13  # GH1 manufacturer code 13, Sercel.
    head[123] = 3  # CSD byte 28
    stamp = (123_456_789).to_bytes(8, 'big', signed=True)
    opaque = bytes(31) + b'\xb0'
    body = bytearray()
    measurements = [(450., 600., 400., 1045, 2100, 0x3000),
                    (1_500_000., 5_000_000., 1_000_000., 1045, 2100, 0x3003),
                    (-7.5, 10., -10., 1033, 2001, 0x3001),
                    (.125, .25, 0., 1122, 2110, 0x3002)]
    for ordinal, code in enumerate((1, 2, 3, None, 1), 1):
        start = 192 + (ordinal-1)*76
        trace = bytearray(base[start:start+52])
        trace[9] = 3
        serial = f'SYNTH-{ordinal}'.encode().ljust(18, b' ')
        sensor = opaque if code is None else stamp + bytes(4) + bytes([code]) + serial + b'\x41'
        measurement = sensor if ordinal == 5 else stamp + struct.pack('>fffHHH', *measurements[ordinal-1]) + bytes(5) + b'\x61'
        body += trace + sensor + measurement + base[start+52:start+76]
    size = len(head) + len(body)
    head[72:88] = size.to_bytes(8, 'big') * 2
    return bytes(head) + bytes(body)


def rev3_wide_mixed_record():
    """Synthetic wide gather with literal Rev 3.0 block sizes and sample values.

    SEG-D 3.0 §§5.1, 5.3–5.5, 7.1–7.3, 7.15–7.19 and 8.2–8.3, 8.16–8.20.
    The dimensions exercise the local mixed-set trial, with invented payloads.
    """
    base = record('3.0')
    gh = bytearray(base[:96])
    ffid = (307).to_bytes(3, 'big')
    gh[:2], gh[32:35] = b'\xff\xff', ffid
    gh[11], gh[22] = 0xf0, 0xff
    gh[28:32] = bytes.fromhex('ff 00 ff ff')
    gh[35:40] = bytes.fromhex('00 02 00 00 01')
    gh[54:62] = bytes.fromhex('00 4f 00 07 d0 00 00 03')
    stamp = REV3_OPTIONAL_TIME_ZERO.to_bytes(8, 'big', signed=True)
    gh[64:72], gh[93] = stamp, 0

    general = b'Synthetic survey'.ljust(31, b' ') + b'\x11'
    general += b''.join(bytes(31) + bytes([code]) for code in range(0xb0, 0xfc))
    descriptors, traces = bytearray(), bytearray()
    ext_ids = (0x50, 0x51, 0x52, 0x61, 0x61, 0x61, 0x41, 0xb8, 0xb9, 0xba)
    optional_extensions = stamp + bytes(23) + b'\x42'
    optional_extensions += b''.join(bytes(31) + bytes([code]) for code in ext_ids)
    zeros = bytes(3000 * 4)
    for set_id, channel_type, count in ((1, 0x70, 3), (2, 0x10, 680)):
        cs = bytearray(base[96:192])
        cs[1:4] = bytes([0, set_id, channel_type])
        cs[4:12] = bytes(8)  # First-sample timing is provided by 0x42.
        cs[12:16] = (3000).to_bytes(4, 'big')
        cs[20:23] = count.to_bytes(3, 'big')
        cs[27] = 12
        descriptors += cs
        for number in range(1, count + 1):
            edited = set_id == 2 and 80 <= number < 230
            th, first_ext = bytearray(20), bytearray(32)
            th[:6] = bytes.fromhex('ff ff 01 ff ff ff')
            th[9], th[11] = 12, 3 if edited else 0
            th[15:20] = bytes([0, set_id]) + ffid
            if set_id == 2:
                station = 1885 + number + 2 * (number > 340)
                first_ext[:6] = b'\xff' * 6
                first_ext[10:15] = (317 << 16).to_bytes(5, 'big', signed=True)
                first_ext[15:20] = (station << 16).to_bytes(5, 'big', signed=True)
            first_ext[21:24] = number.to_bytes(3, 'big')
            first_ext[24:28] = (3000).to_bytes(4, 'big')
            first_ext[31] = 0x40
            traces += th + first_ext + optional_extensions
            value = number if set_id == 2 else -1000 - number
            traces += zeros if edited else struct.pack('>ff', value, -value) + zeros[12:] + struct.pack('>f', value / 4)

    tail = general + descriptors + bytes(4 * 32)  # One extended and three external blocks.
    header_size = len(gh) + len(tail)
    gh[72:88] = (header_size + len(traces)).to_bytes(8, 'big') * 2
    gh[88:92] = header_size.to_bytes(4, 'big')
    return bytes(gh) + tail + traces
