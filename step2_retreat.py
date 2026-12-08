"""Find the onset of the last bilateral withdrawal in a Step2 episode."""
import numpy as np


POSE_KEY = 'cartesian_so3_dict.cartesian_pose_original_state'


def retreat_frame(table, info):
    names = info['features'].get(POSE_KEY, {}).get('names') or []
    indices = []
    for hand in ('left', 'right'):
        for axis in (0, 1):
            variants = [f'{hand}_arm_{kind}_{axis}' for kind in ('state', 'original_state')]
            index = next((names.index(name) for name in variants if name in names), None)
            if index is None or POSE_KEY not in table.column_names:
                raise ValueError('缺少左右手实测平面位置，无法检测双手回撤')
            indices.append(index)
    poses = np.asarray(table[POSE_KEY].to_pylist(), dtype=float)[:, indices]
    # In the robot frame, -X moves toward the torso, +Y left and -Y right.
    # Lateral withdrawal matters when releasing the portafilter from its sides.
    progress = (-poses[:, [0, 2]] + poses[:, [1, 3]] * [1, -1]) / np.sqrt(2)
    fps = info['fps']
    window = max(1, round(0.10 * fps))
    if len(progress) <= window:
        return None
    moving = np.zeros(len(progress), dtype=bool)
    moving[window:] = np.all(progress[window:] - progress[:-window] >= 0.02 * window / fps, axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, moving, False].astype(np.int8)))
    for start, stop in reversed(list(zip(edges[::2], edges[1::2]))):
        baseline = start - window
        if not np.all(progress[stop - 1] - progress[baseline] >= 0.03):
            continue
        # The speed window can include still frames. Locate the first actual
        # displacement of both hands, before the 30 mm confirmation point.
        offsets = np.flatnonzero(np.all(progress[baseline + 1:stop] - progress[baseline] >= 0.0005, axis=1))
        if offsets.size:
            return int(baseline + 1 + offsets[0])
    return None
