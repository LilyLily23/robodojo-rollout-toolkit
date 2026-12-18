"""Schedule one observation-only policy RPC while preserving the incumbent plan and clock."""

from dataclasses import dataclass
from math import ceil, isfinite


@dataclass(frozen=True)
class ShadowRequest:
    observed_at: int
    next_drive: int
    reason: str
    deadline_step: int | None


class ShadowScheduler:
    def __init__(self, nominal_segment=50, limit_per_segment=1):
        if nominal_segment < 2 or limit_per_segment < 1:
            raise ValueError("Require a positive supplemental query budget on a genuine issued segment")
        self.segment=nominal_segment
        self.limit=limit_per_segment
        self.pending=None
        self.bucket=None
        self.used=0
        self.history=[]

    def issue(self, observed_at, next_drive, reason, *, delay_steps=0, deadline_step=None):
        if not isfinite(delay_steps) or observed_at<0 or delay_steps<0:
            raise ValueError("Expected a nonnegative causal query clock")
        if self.pending is not None:
            self.history.append((observed_at,"busy"))
            return None
        bucket=observed_at//self.segment
        if bucket!=self.bucket:
            self.bucket,self.used=bucket,0
        if observed_at>=next_drive or self.used>=self.limit:
            self.history.append((observed_at,"budget"))
            return None
        earliest=observed_at+delay_steps
        if earliest>=next_drive or (deadline_step is not None and ceil(earliest)+1>deadline_step):
            self.history.append((observed_at,"timing"))
            return None
        self.used+=1
        self.pending=ShadowRequest(observed_at,next_drive,reason,deadline_step)
        self.history.append((observed_at,"requested"))
        return self.pending

    def resolve(self, request, available_at, packet):
        if request is not self.pending:
            raise ValueError("Unexpected observation reply")
        self.pending=None
        if not isfinite(available_at) or available_at<request.observed_at:
            raise ValueError("Shadow results require chronological availability")
        if available_at>=request.next_drive or (request.deadline_step is not None and ceil(available_at)+1>request.deadline_step):
            self.history.append((available_at,"late"))
            return None
        self.history.append((available_at,"returned"))
        return packet
