import math


def frameize_pcm16(pcm_bytes: bytes, ms: int, sample_rate: int):
    bytes_per_sample = 2  # 16-bit
    samples_per_frame = int(sample_rate * (ms / 1000.0))
    bytes_per_frame = samples_per_frame * bytes_per_sample
    for i in range(0, len(pcm_bytes), bytes_per_frame):
        yield pcm_bytes[i:i + bytes_per_frame]
