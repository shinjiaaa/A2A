from schema import TopKCandidate, SignalPacket, RiskPacket


def get_dummy_signal_packet() -> SignalPacket:
    return SignalPacket(
        session_id="demo_run_001",
        step=5,
        timestamp="2026-03-25T14:30:12",
        token="the",
        token_id=1996,
        partial_text="This is the",
        max_prob=0.42,
        entropy=1.62,
        margin_top1_top2=0.08,
        top_k=[
            TopKCandidate(rank=1, token="the", token_id=1996, prob=0.42),
            TopKCandidate(rank=2, token="a", token_id=1037, prob=0.34),
            TopKCandidate(rank=3, token="an", token_id=2019, prob=0.10),
            TopKCandidate(rank=4, token="this", token_id=2023, prob=0.06),
            TopKCandidate(rank=5, token="that", token_id=2008, prob=0.03),
        ],
    )


def get_dummy_risk_packet() -> RiskPacket:
    return RiskPacket(
        session_id="demo_run_001",
        step=5,
        timestamp="2026-03-25T14:30:12",
        risk_score=0.81,
        flag=True,
        reason="high entropy and low top-1/top-2 margin",
    )