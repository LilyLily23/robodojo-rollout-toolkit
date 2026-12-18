"""Use the existing withheld-layout code head on pre-RPC simulator sensor samples."""

from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

MONITOR = Path(__file__).resolve().parents[2] / "monitor" / "race-2"
sys.path.insert(0, str(MONITOR))
from features import HeadFeatures, RobotFeatures
from models import ScoreHead


class CodeGate:
    def __init__(self, card):
        self.model = ScoreHead.restore(card["code_head"])
        self.detector = HeadFeatures()
        self.robot = RobotFeatures()
        self.cutoff = card["threshold"]
        self.rules = card["rules"]
        self.used = 0
        self.previous_segment = None
        self.prior_image = None
        self.seen = []
        self.triggered = []
        self.feature_ms = []

    def prime(self, obs):
        self.prior_image = self.detector.update(obs["vision"]["cam_head"]["color"])

    def request(self, obs, q, step, tail, measured_arm, measured_ee, measured_gripper, sent_arm, sent_gripper, *, allow_request=True):
        start = perf_counter_ns()
        row = self.robot.update(measured_ee, measured_arm, sent_arm, measured_gripper, sent_gripper, tail)
        current = self.detector.update(obs["vision"]["cam_head"]["color"])
        fused = np.r_[row, self.prior_image, 1.0, 1/25.0].astype(np.float32)
        self.prior_image = current
        score = float(self.model.score(fused))
        cpu = (perf_counter_ns()-start)/1e6
        self.feature_ms.append(cpu)
        self.seen.append([step, step, score])
        age = step - q
        if (allow_request and self.used < self.rules["triggers_per_rollout"] and q != self.previous_segment and
                self.rules["min_segment_step"] <= age <= self.rules["max_q50_segment_step"] and score >= self.cutoff):
            self.used += 1
            self.previous_segment = q
            self.triggered.append({"observed_at":step, "available_at":step, "score":score, "threshold":self.cutoff,
                                   "head_observed_at":step-1,"sensor_compute_ms":cpu,"age":age})
            return True
        return False

    def report(self):
        return {"raw_head_frame_lag":1,"requested":self.triggered,"score_points":self.seen,
                "features_ms_p50_p95":np.percentile(self.feature_ms,[50,95]).tolist() if self.feature_ms else None,
                "runs_during_paused_sim_step":True, "threshold":self.cutoff}
