"""Detect the Step2-to-Step3 boundary from open grippers and hand retraction."""

import numpy as np


def _first_run(mask, minimum_length):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    for start, end in zip(starts, ends):
        if end - start >= minimum_length:
            return int(start), int(end)
    return None


def detect_step3_boundary(
    right_gripper_command,
    left_gripper_command,
    right_position,
    left_position,
    fps,
    search_start=0,
    open_threshold=1.0,
    closed_threshold=50.0,
    open_duration_sec=0.15,
    retract_distance_m=0.03,
    retract_window_sec=1.5,
):
    """Find the first sustained both-open interval where both hands retract.

    Retraction is measured as each hand's displacement from its position when
    the right gripper starts opening. The returned boundary is the first frame
    at which both hands have crossed the displacement threshold.
    """
    right_gripper = np.asarray(right_gripper_command, dtype=float).reshape(-1)
    left_gripper = np.asarray(left_gripper_command, dtype=float).reshape(-1)
    right_pose = np.asarray(right_position, dtype=float)
    left_pose = np.asarray(left_position, dtype=float)
    n = len(right_gripper)
    if (len(left_gripper) != n or right_pose.shape != (n, 3) or
            left_pose.shape != (n, 3)):
        raise ValueError("Step3 signals must have aligned gripper arrays and Nx3 positions")
    if fps <= 0 or n < 3:
        return {"state": "too_short", "cut_frame": None}

    start = max(0, min(n - 1, int(search_start)))
    min_open_frames = max(2, round(open_duration_sec * fps))
    right_open_runs = []
    offset = start
    for run_start, run_end in _open_runs(right_gripper[start:] <= open_threshold, min_open_frames):
        absolute_start = run_start + offset
        prior_start = max(start, absolute_start - round(2.0 * fps))
        was_closed = np.any(right_gripper[prior_start:absolute_start] >= closed_threshold)
        if was_closed:
            right_open_runs.append((absolute_start, run_end + offset))

    retract_frames = max(1, round(retract_window_sec * fps))
    left_open = np.isfinite(left_gripper) & (left_gripper <= open_threshold)
    for open_start, open_end in right_open_runs:
        pose_right = right_pose[open_start]
        pose_left = left_pose[open_start]
        if not np.all(np.isfinite(pose_right)) or not np.all(np.isfinite(pose_left)):
            continue

        stop = min(n, open_end + retract_frames)
        right_open = np.isfinite(right_gripper[open_start:stop]) & (
            right_gripper[open_start:stop] <= open_threshold
        )
        both_open = left_open[open_start:stop] & right_open
        right_displacement = np.linalg.norm(right_pose[open_start:stop] - pose_right, axis=1)
        left_displacement = np.linalg.norm(left_pose[open_start:stop] - pose_left, axis=1)
        retracted = (
            both_open & np.isfinite(right_displacement) & np.isfinite(left_displacement) &
            (right_displacement >= retract_distance_m) &
            (left_displacement >= retract_distance_m)
        )
        confirmed = _first_run(retracted, max(1, round(0.05 * fps)))
        if confirmed is None:
            continue
        cut_frame = open_start + confirmed[0]
        return {
            "state": "detected",
            "search_start_frame": start,
            "right_open_start_frame": open_start,
            "cut_frame": cut_frame,
            "cut_sec": round(cut_frame / fps, 4),
            "right_retract_distance_m": float(right_displacement[confirmed[0]]),
            "left_retract_distance_m": float(left_displacement[confirmed[0]]),
            "parameters": {
                "open_threshold": open_threshold,
                "closed_threshold": closed_threshold,
                "minimum_open_sec": open_duration_sec,
                "retract_distance_m": retract_distance_m,
                "retract_window_sec": retract_window_sec,
            },
        }

    return {"state": "no_confirmed_boundary", "search_start_frame": start, "cut_frame": None}


def _open_runs(mask, minimum_length):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= minimum_length]


def _roll_angles(six_d):
    first = six_d[:, :3]
    second = six_d[:, 3:]
    first = first / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-8)
    second = second - first * np.sum(first * second, axis=1, keepdims=True)
    second = second / np.maximum(np.linalg.norm(second, axis=1, keepdims=True), 1e-8)
    third = np.cross(first, second)
    return np.arctan2(third[:, 1], third[:, 2])


def detect_step3_step4_boundary(
    right_gripper_command,
    left_gripper_command,
    right_orientation,
    fps,
    step4_start=None,
    open_threshold=1.0,
    flip_rate_degrees_per_frame=0.25,
    minimum_flip_duration_sec=0.10,
    minimum_flip_change_degrees=4.0,
    offset_sec=1.0,
):
    """Search backward from Step4 onset for simultaneous opening and wrist turn.

    The event is the start of a sustained right-wrist roll change while both
    grippers are open. The resulting Step3/Step4 boundary is shifted earlier
    by ``offset_sec``.
    """
    right_gripper = np.asarray(right_gripper_command, dtype=float).reshape(-1)
    left_gripper = np.asarray(left_gripper_command, dtype=float).reshape(-1)
    orientation = np.asarray(right_orientation, dtype=float)
    n = len(right_gripper)
    if len(left_gripper) != n or orientation.shape != (n, 6):
        raise ValueError("Step3/Step4 signals must have aligned gripper arrays and Nx6 orientation")
    if fps <= 0 or n < 3:
        return {"state": "too_short", "step4_boundary_frame": None}

    anchor = n - 1 if step4_start is None else max(0, min(n - 1, int(step4_start)))
    roll = np.rad2deg(_roll_angles(orientation))
    roll_change = np.full(n, np.nan)
    wrapped_change = (roll[1:] - roll[:-1] + 180.0) % 360.0 - 180.0
    roll_change[1:] = np.abs(wrapped_change)
    turning = np.isfinite(roll_change) & (roll_change >= flip_rate_degrees_per_frame)
    both_open = (
        np.isfinite(right_gripper) & np.isfinite(left_gripper) &
        (right_gripper <= open_threshold) & (left_gripper <= open_threshold)
    )
    simultaneous_turn = turning & both_open
    candidate_runs = _open_runs(
        simultaneous_turn[:anchor + 1],
        max(2, round(minimum_flip_duration_sec * fps)),
    )
    candidate_runs = [
        (start, end) for start, end in candidate_runs
        if np.sum(roll_change[start:end]) >= minimum_flip_change_degrees
    ]
    if not candidate_runs:
        return {"state": "no_both_open_wrist_turn", "step4_search_start_frame": anchor,
                "step4_boundary_frame": None}

    # Scanning backward from Step4 selects the latest qualifying turn onset.
    flip_start = candidate_runs[-1][0]

    boundary = max(0, flip_start - round(offset_sec * fps))
    return {
        "state": "detected",
        "step4_search_start_frame": anchor,
        "both_open_wrist_turn_frame": int(flip_start),
        "wrist_flip_start_frame": int(flip_start),
        "step4_boundary_frame": int(boundary),
        "step4_boundary_sec": round(boundary / fps, 4),
        "parameters": {
            "both_gripper_open_threshold": open_threshold,
            "minimum_roll_change_per_frame_degrees": flip_rate_degrees_per_frame,
            "minimum_flip_duration_sec": minimum_flip_duration_sec,
            "minimum_roll_change_degrees": minimum_flip_change_degrees,
            "offset_before_flip_sec": offset_sec,
        },
    }


def detect_step3_middle_boundary(
    right_gripper_state,
    chassis_state,
    fps,
    step3_end=None,
    gripper_open_threshold=50.0,
    gripper_closed_threshold=50.0,
    base_motion_window_sec=0.30,
    minimum_base_translation_m=0.01,
    minimum_base_rotation_rad=0.02,
    minimum_gripper_phase_sec=0.10,
    maximum_carry_duration_sec=8.0,
):
    """Find when the chassis starts moving after the right hand grasps the cup.

    Search backward from the Step3 end for the cup-release opening. In the
    preceding closed-gripper phase, detect chassis translation or rotation
    sustained over a short confirmation window. Return that motion onset.
    """
    gripper = np.asarray(right_gripper_state, dtype=float).reshape(-1)
    chassis = np.asarray(chassis_state, dtype=float)
    n = len(gripper)
    if chassis.shape != (n, 3):
        raise ValueError("right gripper and chassis state must have aligned N and Nx3 arrays")
    if fps <= 0 or n < 3:
        return {"state": "too_short", "cut_frame": None}

    anchor = n - 1 if step3_end is None else max(0, min(n - 1, int(step3_end)))
    minimum_phase_frames = max(2, round(minimum_gripper_phase_sec * fps))
    open_runs = _open_runs(
        np.isfinite(gripper[:anchor + 1]) & (gripper[:anchor + 1] <= gripper_open_threshold),
        minimum_phase_frames,
    )
    closed_runs = _open_runs(
        np.isfinite(gripper[:anchor + 1]) & (gripper[:anchor + 1] >= gripper_closed_threshold),
        minimum_phase_frames,
    )

    release = None
    grasp = None
    for open_start, open_end in reversed(open_runs):
        prior_closed = [
            (start, end) for start, end in closed_runs
            if end <= open_start and any(open_end <= start for _, open_end in open_runs)
        ]
        if not prior_closed:
            continue
        candidate_grasp = prior_closed[-1]
        if open_start - candidate_grasp[1] > maximum_carry_duration_sec * fps:
            continue
        release = (open_start, open_end)
        grasp = candidate_grasp
        break
    if release is None:
        return {"state": "no_cup_release", "search_end_frame": anchor, "cut_frame": None}

    confirmation_frames = max(2, round(base_motion_window_sec * fps))
    motion_start = None
    motion_confirmed = None
    motion_delta = None
    for candidate in range(grasp[0], max(grasp[0], release[0] - confirmation_frames)):
        confirmation = candidate + confirmation_frames
        delta = chassis[confirmation] - chassis[candidate]
        translation = float(np.linalg.norm(delta[:2]))
        rotation = abs(float(delta[2]))
        if (translation >= minimum_base_translation_m or
                rotation >= minimum_base_rotation_rad):
            motion_start = candidate
            motion_confirmed = confirmation
            motion_delta = delta
            break
    if motion_start is None:
        return {
            "state": "no_confirmed_base_motion_after_grasp",
            "search_end_frame": anchor,
            "cup_release_frame": release[0],
            "grasp_start_frame": grasp[0],
            "cut_frame": None,
        }

    return {
        "state": "detected",
        "search_end_frame": anchor,
        "cup_release_frame": release[0],
        "cup_release_confirmed_through_frame": release[1] - 1,
        "grasp_start_frame": grasp[0],
        "motion_confirmation_frame": int(motion_confirmed),
        "base_translation_m": float(np.linalg.norm(motion_delta[:2])),
        "base_rotation_rad": abs(float(motion_delta[2])),
        "cut_frame": int(motion_start),
        "cut_sec": round(motion_start / fps, 4),
        "parameters": {
            "gripper_open_threshold": gripper_open_threshold,
            "gripper_closed_threshold": gripper_closed_threshold,
            "base_motion_window_sec": base_motion_window_sec,
            "minimum_base_translation_m": minimum_base_translation_m,
            "minimum_base_rotation_rad": minimum_base_rotation_rad,
            "minimum_gripper_phase_sec": minimum_gripper_phase_sec,
            "maximum_carry_duration_sec": maximum_carry_duration_sec,
        },
    }


def detect_switch_lift(right_position, right_gripper, fps, step3_start, middle_frame, cup_grasp):
    """Trace a switch operation back to the beginning of the right arm's ascent."""
    position = np.asarray(right_position, dtype=float)
    gripper = np.asarray(right_gripper, dtype=float)
    if position.shape != (gripper.size, 3) or gripper.ndim != 1:
        raise ValueError("Switch detection requires aligned right-arm XYZ and gripper samples")
    if middle_frame is None or cup_grasp is None:
        return {"state": "missing_middle_anchor", "frame": None}
    start = 0 if step3_start is None else step3_start + 1
    if fps <= 0 or not 0 <= start < cup_grasp <= middle_frame < len(gripper):
        return {"state": "invalid_search_interval", "frame": None}

    # The grasp associated with chassis motion is holding the cup. Only inspect
    # completed close-and-release cycles before that grasp.
    signal = gripper[start:cup_grasp]
    phase = max(2, round(0.1 * fps))
    closed = _open_runs(signal >= 50, phase)
    opened = _open_runs(signal <= 10, phase)
    lag = max(1, round(0.1 * fps))
    latest_close = None
    lift_frame = None
    for first, end in reversed(closed):
        before = [run for run in opened if run[1] <= first]
        if not before or not any(a >= end for a, _ in opened):
            continue
        close = start + first
        if latest_close is None:
            latest_close = close
        held = position[close:start + end]
        if not np.isfinite(held).all() or np.max(np.linalg.norm(held - held[0], axis=1)) < 0.005:
            continue
        lo = max(start + before[-1][0], close - round(3 * fps))
        hi = min(start + end, close + round(0.4 * fps) + 1)
        z = position[lo:hi, 2]
        if len(z) <= lag or not np.isfinite(z).all():
            continue
        # A short forward difference rejects stationary jitter. Walk back to the
        # foot of the last sustained rise near closure, including a short hold.
        rising = z[lag:] - z[:-lag] >= 0.001
        for a, b in reversed(_open_runs(rising, phase)):
            peak = min(len(z) - 1, b - 1 + lag)
            if lo + peak < close - round(0.6 * fps) or lo + a >= close:
                continue
            if z[peak] - z[a] < 0.025 or z[close - lo] - z[a] < 0.001:
                continue
            # A forward difference can start up to lag frames before motion.
            onset = a + int(np.flatnonzero(z[a:peak + 1] >= z[a] + 0.0005)[0])
            frame = lo + onset
            if frame >= close:
                continue
            lift_frame = frame
            break
        if lift_frame is not None:
            # Use the closure paired with this ascent when checking the fallback.
            latest_close = close
            break

    if latest_close is None:
        return {"state": "no_confirmed_switch_lift", "frame": None}

    lift_lead = (middle_frame - lift_frame) / fps if lift_frame is not None else None
    close_lead = (middle_frame - latest_close) / fps
    evidence = {"candidate_frame": lift_frame, "candidate_lead_sec": lift_lead,
                "gripper_close_frame": latest_close, "gripper_close_lead_sec": close_lead,
                "middle_frame": middle_frame}
    if lift_frame is not None:
        frame, source, reason = lift_frame, "arm_lift", "confirmed_lift"
    else:
        frame, source, reason = latest_close, "gripper_close", "no_confirmed_lift"
    return {"state": "detected", "source": source, "reason": reason,
            "frame": frame, "sec": round(frame / fps, 4), **evidence}
