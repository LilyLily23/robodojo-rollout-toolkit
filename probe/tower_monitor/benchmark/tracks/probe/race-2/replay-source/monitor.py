"""Build-tower state and prefix-only scores shared by replay and shadow mode."""

import numpy as np

BLOCK_NAMES = [f"rigid/block/block#{index}" for index in range(8)]
COMMIT_STEPS = 16
LOSS_STEPS = 12
NEAR, FAR = 5, 25


def trailing_min(values, size):
    padded = np.pad(values, ((size - 1, 0), (0, 0)), constant_values=0)
    return np.lib.stride_tricks.sliding_window_view(padded, size, axis=0).min(axis=-1)


def tower_state(pos, quat, velocity, angular, origin_z=None):
    """Find committed pieces using only observations through the current row."""
    speed = np.linalg.norm(velocity, axis=2)
    spin = np.linalg.norm(angular, axis=2)
    w, x, y, _ = np.moveaxis(quat, -1, 0)
    upright = 1 - 2 * (x * x + y * y)
    upright[:, 4] = 2 * (y[:, 4] * quat[:, 4, 3] + w[:, 4] * x[:, 4])
    relative = pos - pos[:, :1]
    dx, dy, dz = np.moveaxis(relative, -1, 0)
    base_ready = pos[:, 0, 2] >= (pos[0, 0, 2] if origin_z is None else origin_z) + .025
    inside = np.zeros_like(speed, dtype=bool)
    inside[:, 0] = base_ready
    legs = [1, 2, 5, 6]
    inside[:, legs] = (
        (np.abs(dz[:, legs] - .029) < .013) & (np.abs(dy[:, legs]) < .045)
        & (np.abs(np.abs(dx[:, legs]) - .093) < .044)
    )
    for block, height in ((7, .058), (3, .075), (4, .094)):
        inside[:, block] = (np.abs(dz[:, block] - height) < .012) & (np.hypot(dx[:, block], dy[:, block]) < .038)
    supported = inside.copy()
    supported[:, 7] &= inside[:, [1, 5]].any(axis=1) & inside[:, [2, 6]].any(axis=1)
    supported[:, 3] &= supported[:, 7]
    supported[:, 4] &= supported[:, 3]
    settled = supported & base_ready[:, None] & (upright > .965) & (speed < .037) & (spin < 1.35)
    confirmed = trailing_min(settled, COMMIT_STEPS)
    active = np.maximum.accumulate(confirmed, axis=0)
    first = confirmed.argmax(axis=0)
    anchor = pos[first, np.arange(pos.shape[1])]
    shift = np.linalg.norm(pos[:, :, :2] - anchor[None, :, :2], axis=2)
    drop = anchor[None, :, 2] - pos[:, :, 2]
    return active, shift, drop, upright, speed, spin


def first_loss(state):
    """Grade sustained structural loss from complete replay, including later frames."""
    active, shift, drop, upright, _, _ = state
    lost = active & ((drop >= .020) | ((shift >= .042) & (upright < .906)))
    confirmed = trailing_min(lost, LOSS_STEPS)
    rows = np.flatnonzero(confirmed.any(axis=1))
    if not len(rows):
        return None
    end = int(rows[0])
    return {"step": end - LOSS_STEPS + 2, "confirmed": end + 1,
            "blocks": np.flatnonzero(confirmed[end]).tolist()}


def board_approach_score(pos, quat, velocity, active):
    board = 7
    height = pos[..., board, 2] - pos[..., 0, 2]
    in_motion = (np.abs(pos[..., board, 1] - pos[..., 0, 1]) < .25) & (velocity[..., board, 1] > .08)
    carried = active[..., 0] & ~active[..., board] & (height > .005) & (height < .09)
    x, y = quat[..., board, 1], quat[..., board, 2]
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
    return np.where(carried & in_motion, tilt, 0)


class MotionMonitor:
    """Online state for the structure-motion baseline."""

    def __init__(self, threshold, method="motion"):
        self.threshold = threshold
        self.method = method
        self.history = []
        self.active = np.zeros(8, dtype=bool)
        self.origin_z = None

    def update(self, pos, quat, velocity, angular):
        if self.origin_z is None:
            self.origin_z = pos[0, 2]
        score = float(np.where(self.active, np.linalg.norm(velocity, axis=1), 0).max())
        self.history.append((pos, quat, velocity, angular))
        if len(self.history) > COMMIT_STEPS:
            self.history.pop(0)
        if len(self.history) == COMMIT_STEPS:
            arrays = [np.stack(channel) for channel in zip(*self.history, strict=True)]
            self.active |= tower_state(*arrays, origin_z=self.origin_z)[0][-1]
        if self.method == "board_approach":
            score = float(board_approach_score(pos[None], quat[None], velocity[None], self.active[None])[0])
        return score, score > self.threshold


def differences(values, lag):
    return values - values[np.maximum(0, np.arange(len(values)) - lag)]


def features(pos, quat, velocity, state, ee, arms, target, grip, grip_target):
    active, shift, drop, upright, speed, spin = state
    active_motion = active.copy()
    active_motion[1:] &= active[:-1]
    active_motion[0] = False
    motion = np.where(active_motion, speed, 0).max(axis=1)
    falling = np.where(active_motion, np.maximum(-velocity[:, :, 2], 0), 0).max(axis=1)
    distance = np.linalg.norm(ee[:, :, None, :] - pos[:, None, :, :], axis=3)
    near = np.where(active[:, None, :], distance, 1).min(axis=(1, 2))
    ee_velocity = differences(ee, 4) / (4 / 25)
    unit = (pos[:, None] - ee[:, :, None]) / np.maximum(distance[:, :, :, None], 1e-4)
    closing = np.sum(ee_velocity[:, :, None] * unit, axis=3)
    approach = np.where(active[:, None, :] & (distance < .13), closing, 0).max(axis=(1, 2))
    disturbed = np.where(active_motion, shift, 0).max(axis=1)
    tilt = np.where(active_motion, 1 - upright, 0).max(axis=1)
    spin_max = np.where(active_motion, spin, 0).max(axis=1)
    moving_down = np.maximum.reduce([falling, np.r_[0, falling[:-1]]])
    robot = np.column_stack((ee.reshape(len(ee), -1), ee_velocity.reshape(len(ee), -1),
                             np.linalg.norm(differences(target, 4), axis=2),
                             np.linalg.norm(target - arms, axis=2), grip, grip_target,
                             differences(grip_target, 4)))
    scene = np.column_stack((motion, falling, spin_max, disturbed, tilt, near, approach, active.sum(axis=1)))
    relative = pos[:, :, None] - pos[:, None, :]
    relative_velocity = velocity[:, :, None] - velocity[:, None, :]
    time = -np.sum(relative * relative_velocity, axis=3) / np.maximum(.0001, np.sum(relative_velocity ** 2, axis=3))
    projected = relative + relative_velocity * np.clip(time, 0, .28)[:, :, :, None]
    clearance = np.linalg.norm(projected, axis=3)
    closing_pair = (~active[:, :, None]) & active[:, None, :] & (time > 0) & (speed[:, :, None] > .06)
    sweep = np.where(closing_pair, np.maximum(0, .11 - clearance) * speed[:, :, None], 0).max(axis=(1, 2))
    board = 7
    relative_height = pos[:, board, 2] - pos[:, 0, 2]
    carrying_board = active[:, 0] & ~active[:, board] & (relative_height > .005) & (relative_height < .09)
    board_tilt = np.degrees(np.arccos(np.clip(upright[:, board], -1, 1)))
    tilted_board = np.where(carrying_board & (distance[:, :, board].min(axis=1) < .13), board_tilt, 0)
    board_approach = board_approach_score(pos, quat, velocity, active)
    upper_sweep = np.where(closing_pair[:, [3, 4], board],
                           np.maximum(0, .11 - clearance[:, [3, 4], board]) * speed[:, [3, 4]], 0).max(axis=1)
    staged = np.maximum(board_approach / 27.96756, upper_sweep / .10394)
    scores = {"motion": motion, "downward": moving_down * (1 + np.maximum(0, .12 - near) / .12),
              "sweep": sweep, "tilted_board": tilted_board, "board_approach": board_approach, "staged": staged}
    return robot, scene, scores
