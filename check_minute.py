"""Verify orbit60.py editions. Usage: python check_minute.py Black-Hole-Merger"""
from pathlib import Path
import sys
import av
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
FPS, HZ, N = 30, 48_000, 1800
SPF = HZ // FPS
EDITIONS = (('Code.mp4', 1), ('4K-Code.mp4', 2), ('4K-Master.mkv', 2))
# Blank patches in the art and code regions, in Full HD coordinates.
FIELDS = ((6, 6, 30, 25), (1050, 6, 1074, 25),
          (6, 1276, 30, 1298), (1050, 1276, 1074, 1298),
          (6, 1326, 28, 1360), (1054, 1326, 1074, 1360),
          (6, 1870, 28, 1906), (1054, 1870, 1074, 1906))


def plane_array(plane):
    return np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)[:, :plane.width]


def picture(frame, master, k, n):
    # The monochrome H.264 master is full range. Never apply a YUV-to-RGB
    # conversion here, because its Y plane stores the actual grayscale bytes.
    if master:
        assert frame.format.name in ('yuvj420p', 'yuv420p', 'gray') and frame.color_range == 2
    else:
        assert frame.format.name == 'yuv420p' and frame.color_range == 1
    y = plane_array(frame.planes[0])
    white = 255 if master else 235
    low = min(float(y[b*k:d*k, a*k:c*k].mean()) for a, b, c, d in FIELDS)
    assert low >= white-3, ('background', n, low)
    for plane in frame.planes[1:]:
        uv = plane_array(plane)[::12*k, ::12*k]
        assert uv.min() >= 125 and uv.max() <= 131, ('colour cast', n)
    art = y[:1308*k:8*k, ::8*k]
    panel = y[1390*k:1840*k:8*k, ::8*k]
    assert (art > 180).mean() > .5, ('dark picture', n)
    assert (panel > 190).mean() > .65, ('dark editor', n)
    text = y[1390*k:1840*k:3*k, 130*k:1035*k:3*k]
    assert (text < 155).sum() > 110, ('missing code', n)
    return y, low


def verify_reference(name, n, raw, k, master):
    with Image.open(BASE / f'{name}-render-{n}.png') as ref:
        assert ref.mode == 'L' and ref.size == (2160, 3840)
        if master:
            assert np.array_equal(raw, np.asarray(ref)), ('lossless Y mismatch', n)
            return
        if k == 1:
            ref = ref.resize((1080, 1920), Image.Resampling.LANCZOS)
        expected = np.asarray(ref, dtype='f') * (219./255.) + 16.
        err = np.abs(raw - expected)
        assert err.mean() < 2.5 and err[1308*k:].mean() < 3., ('preview mismatch', n)


def verify_edition(path, name, k, signal, count):
    master = path.suffix == '.mkv'
    seconds = count // FPS
    with av.open(str(path)) as c:
        assert len(c.streams.video) == len(c.streams.audio) == 1
        v, a = c.streams.video[0], c.streams.audio[0]
        v.codec_context.thread_count = 4
        assert (v.average_rate, v.codec_context.width, v.codec_context.height) == (FPS, 1080*k, 1920*k)
        assert v.codec_context.name == 'h264'
        assert a.codec_context.name == ('pcm_f32le' if master else 'aac')
        assert a.codec_context.sample_rate == HZ and a.codec_context.layout.nb_channels == 2
        assert c.duration == seconds * av.time_base, ('container duration', c.duration)
        for stream in (v, a):
            if stream.duration is not None:
                assert stream.duration * stream.time_base == seconds
        n, samples, low, parts = 0, 0, 255., []
        previous = None
        for f in c.decode(video=0, audio=0):
            assert f.pts is not None
            if isinstance(f, av.AudioFrame):
                # Matroska may round PTS to milliseconds. AAC times are exact.
                error = abs(f.time - samples / HZ)
                assert error <= (.000501 if master else .5 / HZ), ('audio timestamp', samples, f.time)
                data = f.to_ndarray()
                parts.append(data.T if f.format.is_planar else data.reshape(-1, 2))
                samples += f.samples
                continue
            assert abs(f.time - n / FPS) <= (.000501 if master else 1.e-7), ('video timestamp', n, f.time)
            raw, field = picture(f, master, k, n)
            low = min(low, field)
            if n in (0, 52, 292, 381, count-1):
                verify_reference(name, n, raw, k, master)
            # Ignore all changing labels, time counters and source highlighting.
            art = raw[170*k:1140*k:4*k, ::4*k].copy()
            assert (art < 205).sum() > 10, ('missing geometry', n)
            if previous is not None:
                assert not np.array_equal(previous, art), ('frozen graphics', n)
            previous = art
            n += 1
        assert n == count, ('frame count', n, count)
        assert len(signal) <= samples < len(signal) + (1 if master else 1024), ('samples', samples)
        audio = np.concatenate(parts)[:len(signal)]
        assert audio.shape == signal.shape and np.isfinite(audio).all()
        if master:
            assert np.array_equal(audio, signal), 'PCM mismatch'
        # Check each second of each channel against the original sample timeline.
        actual = audio.reshape(seconds, HZ, 2)
        ref = signal.reshape(seconds, HZ, 2)
        def dot(x, y):
            return np.einsum('ijk,ijk->ik', x, y, dtype='f8')
        corr = dot(actual, ref) / np.sqrt(dot(actual, actual) * dot(ref, ref))
        assert corr.min() > .97, ('audio alignment', corr.min())
        print(path.name, n, 'frames', seconds, 's', 'white min', round(low, 3),
              'of', 255 if master else 235, 'audio min', round(corr.min(), 6),
              'verified', flush=True)


def check(name):
    assert name and Path(name).name == name
    trial = name.endswith('-trial')
    out = BASE / ('white-trial' if trial else 'Готово')
    count = 30 if trial else N
    signal = np.load(BASE / (name+'-pcm.npy'), allow_pickle=False)
    assert signal.shape == (N*SPF, 2)
    signal = signal[:count*SPF]
    assert np.abs(signal).max() < 1 and np.isfinite(signal).all()
    for suffix, k in EDITIONS:
        verify_edition(out / (name+'-'+suffix), name, k, signal, count)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O so validation checks remain enabled.')
    if len(sys.argv) < 2:
        raise SystemExit('Specify one or more film names, for example Black-Hole-Merger')
    for item in sys.argv[1:]:
        check(item)


