"""Check 30-second white-background engineering reels in a single decode per file."""
from pathlib import Path
import sys
import av
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
OUT = BASE / 'Готово'
N = 900
# Clear areas in 1080 x 1920 coordinates. Avoid titles, rules and line highlights.
FIELDS = ((6, 6, 30, 25), (1050, 6, 1074, 25),
          (6, 1276, 30, 1298), (1050, 1276, 1074, 1298),
          (6, 1326, 28, 1360), (1054, 1326, 1074, 1360),
          (6, 1870, 28, 1906), (1054, 1870, 1074, 1906))


def plane_array(plane):
    return np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)[:, :plane.width]


def inspect_frame(frame, master, scale, n):
    assert frame.format.name == ('gbrp' if master else 'yuv420p'), frame.format.name
    channels = [plane_array(p) for p in frame.planes]
    # RGB is full-range. Limited-range BT.709 white is Y=235, U=V=128.
    limit = 252 if master else 232
    darkest = 255
    for i, channel in enumerate(channels):
        step = 1 if master or i == 0 else 2
        for x, y, X, Y in FIELDS:
            tile = channel[y*scale//step:Y*scale//step, x*scale//step:X*scale//step]
            if master or i == 0:
                level = float(tile.mean())
                assert level >= limit, ('background', n, x, y, i, level)
                darkest = min(darkest, level)
            else:
                assert abs(float(tile.mean()) - 128.) <= 3., ('background tint', n, x, y, i)
    raw = channels[0]
    # Test the interior too, so that a dark frame with a white border fails.
    stride = 8*scale
    art = raw[:1308*scale:stride, ::stride]
    code = raw[1390*scale:1840*scale:stride, ::stride]
    assert (art > 180).mean() > .5, ('dark picture', n)
    assert (code > 190).mean() > .65, ('dark editor', n)
    if n % 25 == 0 or n >= N-31:
        text = raw[1390*scale:1840*scale:3, 130*scale:1035*scale:3]
        assert (text < 155).sum() > 110, ('missing code', n)
    return raw, darkest


def check(name):
    signal = np.load(BASE / (name+'-pcm.npy'))
    assert signal.shape == (N*1600, 2)
    assert np.abs(signal).max() < 1 and np.isfinite(signal).all()
    for suffix, k in [('Code.mp4', 1), ('4K-Code.mp4', 2), ('4K-Master.mkv', 2)]:
        path = OUT / (name+'-'+suffix)
        master = path.suffix == '.mkv'
        with av.open(str(path)) as c:
            v, a = c.streams.video[0], c.streams.audio[0]
            v.codec_context.thread_count = 4
            assert (v.average_rate, v.codec_context.width, v.codec_context.height) == (30, 1080*k, 1920*k)
            assert a.codec_context.sample_rate == 48000 and a.codec_context.layout.nb_channels == 2
            if not master:
                assert v.duration*v.time_base == a.duration*a.time_base == N/30
            n, low, parts = 0, 255., []
            for f in c.decode(video=0, audio=0):
                if isinstance(f, av.AudioFrame):
                    data = f.to_ndarray()
                    parts.append(data.T if f.format.is_planar else data.reshape(-1, 2))
                    continue
                assert abs(f.time - n/30.) < .00057, ('timestamp', n, f.time)
                raw, level = inspect_frame(f, master, k, n)
                low = min(low, level)
                if master and n in (0, 52, 292, 381, N-1):
                    with Image.open(BASE / f'{name}-render-{n}.png') as ref:
                        assert np.array_equal(np.asarray(ref), f.to_ndarray(format='rgb24')), ('RGB', n)
                if n >= N-31:
                    active = raw[192*k:1130*k:4, 0:1080*k:4].astype('i2')
                    if n > N-31:
                        assert abs(active-prev).mean() > .007, (n, 'static')
                    prev = active
                n += 1
            assert n == N, n
            audio = np.concatenate(parts)[:N*1600]
            assert audio.shape == signal.shape
            if master:
                assert np.array_equal(audio, signal), 'PCM mismatch'
            correlation = (np.sum(audio*signal, dtype='f8') /
                np.sqrt(np.sum(audio**2, dtype='f8')*np.sum(signal**2, dtype='f8')))
            assert correlation > .97
            print(name, suffix, n, 'white min', round(low, 3), 'of', 255 if master else 235,
                  'audio', round(correlation, 6), flush=True)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Specify Tokamak or Aero-Turbine')
    for item in sys.argv[1:]:
        check(item)
