"""Forward kinematics for the X5 link6 and action-based detector scores."""

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


ROBOT = Path("/media/star/Work/Sim/projects/RoboDojo")
URDF = ROBOT / "Assets" / "Robots" / "x5" / "X5A.urdf"
JOINT_CONFIG = ROBOT / "third_party" / "curobo" / "robot" / "x5_v2" / "robot_config.yml"
ROOT_CONFIG = ROBOT / "env_cfg" / "robot" / "dual_x5.yml"


def vector(element, field):
    return np.fromstring(element.attrib.get(field, "0 0 0"), sep=" ")


class WristPositions:
    def __init__(self, urdf=URDF, joints=JOINT_CONFIG, roots=ROOT_CONFIG):
        chains = ElementTree.parse(urdf).getroot()
        keys = yaml.safe_load(joints.read_text())
        root = yaml.safe_load(roots.read_text())["robots"]
        self.base_translation = np.asarray([arm["default_root_pos"] for arm in root], dtype=float)
        base_quat = np.asarray([arm["default_root_rot"] for arm in root], dtype=float)
        self.base_rotation = Rotation.from_quat(base_quat[:, [1, 2, 3, 0]]).as_matrix()
        self.urdf = urdf
        self.joints = joints
        self.roots = roots
        connected = keys.get("base_link", "base_link")
        self.chain = []
        for name in keys["arm_joints_name"]:
            info = chains.find(f"joint[@name='{name}']")
            if info is None or info.attrib["type"] != "revolute" or info.find("parent").attrib["link"] != connected:
                raise ValueError("X5 ordered arm joint does not match the kinematic chain")
            origin = info.find("origin")
            xyz, rpy = vector(origin, "xyz"), vector(origin, "rpy")
            axis = vector(info.find("axis"), "xyz")
            self.chain.append((xyz, Rotation.from_euler("xyz", rpy).as_matrix(), axis / np.linalg.norm(axis)))
            connected = info.find("child").attrib["link"]
        if len(self.chain) != 6 or connected != keys["ee_link"]:
            raise ValueError("The chain must end at the stock observed end-effector link")

    def __call__(self, joints):
        actions = np.asarray(joints, dtype=np.float64)
        if actions.shape[-1] < 12 or not np.isfinite(actions).all():
            raise ValueError("Expected finite left and right six-joint absolute actions")
        joint_angles = actions[..., :12].reshape(-1, 2, 6)
        n = len(joint_angles)
        xyz = np.broadcast_to(self.base_translation, (n, 2, 3)).copy()
        rotation = np.broadcast_to(self.base_rotation, (n, 2, 3, 3)).copy()
        for index, (translation, origin_rotation, axis) in enumerate(self.chain):
            xyz += rotation @ translation
            rotvec = (joint_angles[:, :, index, None] * axis).reshape(-1, 3)
            active_rotation = Rotation.from_rotvec(rotvec).as_matrix().reshape(n, 2, 3, 3)
            rotation = rotation @ origin_rotation @ active_rotation
        return xyz.reshape(*actions.shape[:-1], 2, 3)


def acc_score(old_positions, new_positions, ages, min_motion=.001):
    horizon = len(old_positions)
    if horizon != len(new_positions) or not 0 < ages:
        raise ValueError("ACC requires a shared generated horizon and an advancing execution clock")
    if ages >= horizon:
        return None
    old_suffix, new_prefix = old_positions[ages:], new_positions[:horizon-ages]
    # The policy outputs absolute positions after forward kinematics.
    scale = np.maximum(np.ptp(new_prefix, axis=0), min_motion)
    return float(np.mean(np.abs(old_suffix-new_prefix) / scale))


def calibrated_cell_widths(positions, factor=.01):
    spans = np.ptp(positions, axis=0)
    if spans.shape != (2, 3) or not np.isfinite(spans).all() or np.any(spans.max(axis=1) <= 0):
        raise ValueError("Each calibrated wrist requires at least one Cartesian direction of motion")
    return factor * np.where(spans == 0, spans.max(axis=1, keepdims=True), spans)


def entropy_profile(samples, cell_sizes):
    if samples.ndim != 4 or samples.shape[0] < 2 or samples.shape[2:] != (2, 3):
        raise ValueError("Expected genuinely independent draws over [K,H,2,3] Cartesian samples")
    if np.asarray(cell_sizes).shape != (2, 3) or not np.all(np.asarray(cell_sizes) > 0):
        raise ValueError("Invalid Cartesian calibration widths")
    profile = []
    for action_slot in np.moveaxis(samples, 1, 0):
        endpoints = []
        for positions, widths in zip(action_slot.swapaxes(0,1), cell_sizes, strict=True):
            min_value, max_value = positions.min(axis=0), positions.max(axis=0)
            origin = min_value-.01*(max_value-min_value)
            cells = np.floor((positions-origin)/widths).astype(np.int64)
            counts = np.unique(cells, return_counts=True, axis=0)[1] / len(positions)
            endpoints.append(float(-np.sum(counts*np.log2(counts))))
        profile.append(endpoints)
    return np.array(profile)
