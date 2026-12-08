"""Read the current byte rate from ks3util's Chinese or English progress output."""
import re
import time

RATE = re.compile(r"(?<!\w)(?:速度|speed)\s*[:：]\s*(?:(\d+(?:\.\d+)?)\s*([KMGT]?)i?B|\?)/s\b", re.I)


def record_speed(task, line):
    match = RATE.search(line)
    if match:
        # ks3util scales its KB, MB, etc. by 1024.
        if match[1] is None:
            task.pop("_speed_sample", None)
        else:
            power = ("", "K", "M", "G", "T").index(match[2].upper())
            task["_speed_sample"] = (time.monotonic(), float(match[1]) * 1024 ** power / 1_000_000)


def with_speed(task):
    result = task.copy()
    sample = result.pop("_speed_sample", None)
    result["speed_mb_s"] = sample[1] if sample and 0 <= time.monotonic() - sample[0] < 5 else None
    return result
