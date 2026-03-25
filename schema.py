from dataclasses import dataclass, field, asdict
from typing import List

@dataclass
class TopKCandidate:
    rank: int
    token: str
    token_id: int
    prob: float

@dataclass
class SignalPacket:
    session_id: str
    step: int
    timestamp: str

    token: str
    token_id: int
    partial_text: str

    max_prob: float
    entropy: float
    margin_top1_top2: float
    top_k: List[TopKCandidate] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

@dataclass
class RiskPacket:
    session_id: str
    step: int
    timestamp: str

    risk_score: float
    flag: bool
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)