"""Shared automatic lift-onset detector used by Step4 review tools."""

import numpy as np


def _rotation_matrices(six_d):
    first = six_d[:, :3]
    second = six_d[:, 3:]
    first = first / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-8)
    second = second - first * np.sum(first * second, axis=1, keepdims=True)
    second = second / np.maximum(np.linalg.norm(second, axis=1, keepdims=True), 1e-8)
    third = np.cross(first, second)
    return np.stack((first, second, third), axis=2)


def _runs(mask):
    if not mask:
        return []
    result = []
    start, value = 0, bool(mask[0])
    for index in range(1, len(mask)):
        current = bool(mask[index])
        if current != value:
            result.append((start, index, value))
            start, value = index, current
    result.append((start, len(mask), value))
    return result


def _infer_latest_lift(left_command, fps):
    """Find the latest sustained lift onset in the supplied sequence."""
    if len(left_command) < 12:
        return None

    rotations = _rotation_matrices(left_command[:, 3:9])
    roll = np.arctan2(rotations[:, 2, 1], rotations[:, 2, 2])
    tilted = (roll >= np.deg2rad(-105)) & (roll <= np.deg2rad(-65))

    vertical_window = max(3, round(0.10 * fps))
    left_padding = vertical_window // 2
    right_padding = vertical_window - 1 - left_padding
    padded_vertical = np.pad(left_command[:, 2], (left_padding, right_padding), mode="edge")
    vertical = np.convolve(padded_vertical, np.ones(vertical_window) / vertical_window, mode="valid")
    upward = np.diff(vertical)
    minimum_lift = max(3, round(0.10 * fps))
    clear_lift_window = max(minimum_lift, round(0.50 * fps))
    rising = (upward >= 0.00035).tolist()
    candidates = []
    for start, end, is_rising in _runs(rising):
        if not is_rising or end - start < minimum_lift or not tilted[start]:
            continue
        confirmation = start + clear_lift_window
        if confirmation < len(vertical) and vertical[confirmation] - vertical[start] >= 0.008:
            candidates.append((start, end))

    if not candidates:
        return None

    merge_gap = max(2, round(0.35 * fps))
    clusters = []
    for start, end in candidates:
        if clusters:
            prior_start, prior_end = clusters[-1]
            gap = start - prior_end
            height_drop = vertical[start] - vertical[prior_start]
            if gap <= merge_gap and height_drop >= -0.003:
                clusters[-1] = (prior_start, end)
                continue
        clusters.append((start, end))

    return clusters[-1][0]


def infer_sequences(left_command, fps, count=1, previous_search_gap_sec=3.0):
    """Find the latest lift, then search again starting 3 seconds before its onset."""
    last_lift = _infer_latest_lift(left_command, fps)
    if last_lift is None:
        return []
    if int(count) < 2:
        return [last_lift]

    previous_search_end = max(0, last_lift - round(previous_search_gap_sec * fps))
    previous_lift = _infer_latest_lift(left_command[:previous_search_end], fps)
    if previous_lift is None:
        return [last_lift]
    return [previous_lift, last_lift]


def infer_sequence(left_command, fps):
    """Return the onset frame of the last sustained lift in the Step4 pose."""
    sequences = infer_sequences(left_command, fps, count=1)
    return sequences[-1] if sequences else None
