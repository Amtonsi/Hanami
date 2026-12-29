"""Проверяем готовый ролик, включая отсутствие звуковой дорожки в превью."""
from argparse import ArgumentParser
from fractions import Fraction
import av


def check(path, silent):
    with av.open(path) as media:
        if len(media.streams.video) != 1:
            raise ValueError("Ожидается один видеопоток")
        if silent and len(media.streams) != 1:
            raise ValueError("В беззвучной версии должен быть только видеопоток")
        video = media.streams.video[0]
        if (video.codec_context.width, video.codec_context.height) != (1080, 1920):
            raise ValueError("Ожидается разрешение 1080 × 1920")
        if video.codec_context.name != "h264" or video.average_rate != 30:
            raise ValueError("Ожидается H.264 с частотой 30 кадров/с")
        count = 0
        for frame in media.decode(video=0):
            if frame.pts * frame.time_base != Fraction(count, 30):
                raise ValueError(f"Неверная временная метка кадра {count + 1}")
            count += 1
        if count != 900 or video.duration * video.time_base != 30:
            raise ValueError("Нужны 900 кадров и длительность 30 секунд")
        print(f"OK | 1080x1920 | 30 fps | {count} frames | 30 s | audio tracks: {len(media.streams.audio)}")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--silent", action="store_true")
    args = parser.parse_args()
    check(args.video, args.silent)
