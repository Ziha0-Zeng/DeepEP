"""CPU checks for rank-local timeline boundaries and Chrome Trace export."""

import runpy
from pathlib import Path

import pytest


_HERE = Path(__file__).parent
_DISPATCH = runpy.run_path(str(_HERE / "dispatch_timeline.py"))
_METRICS = runpy.run_path(str(_HERE / "dispatch_metrics.py"))
_COMBINE = runpy.run_path(str(_HERE / "combine_chunks.py"))


def dispatch_records(world, fp8, weights):
    clock = 2**55
    profiles, timelines = [], []
    for core in range(64):
        profile, timeline = [0] * 32, [0] * _DISPATCH["WORDS"]
        profile[:8] = [clock + t for t in (10, 20, 21, 40, 130, 140, 150, 180)]
        profile[26:31] = [0x44504550, 0, core, 1, 16]
        timeline[0], timeline[15] = clock + 160, 1
        if core < 7:
            profile[8:11] = [clock + t for t in (132, 133, 135)]
            profile[13] = core + 1
            profile[16:20] = [clock + t for t in (43, 44, 45, 46)]
            timeline[1:4] = [clock + t for t in (42, 134, 131)]
        elif (world == 8 and core < 32) or 24 <= core < 32:
            timeline[3], timeline[4], timeline[6] = clock + 131, clock + 50, clock + 133
            if core == (7 if world == 8 else 24):
                timeline[5] = clock + 60
        elif 8 <= core < 24:
            profile[8:14] = [clock + t for t in (42, 50, 60, 70, 80, 100)]
            timeline[7] = clock + 90
        elif core == 7:
            profile[16:24] = [clock + t for t in range(51, 59)]
        else:
            worker = core - 32
            profile[31] = clock + 70
            if weights:
                timeline[8:11] = [clock + t for t in (45, 50, 68)]
                if 0 < worker < world:
                    timeline[16:20] = [worker, clock + 51, clock + 55, clock + 60]
                profile[14:16] = [clock + 50, clock + 68]
            if fp8:
                timeline[11] = profile[16] = clock + 74
                profile[14], profile[15], profile[17] = clock + 89, clock + 119, clock + 89
                owner = worker % world
                if owner:
                    timeline[80:84] = [owner, clock + 91, clock + 101, clock + 117]
        profiles.append(profile)
        timelines.append(timeline)
    return profiles, timelines


@pytest.mark.parametrize(("world", "fp8", "weights"), [(8, True, False), (32, True, True), (32, False, False)])
def test_dispatch_trace_stages(world, fp8, weights):
    profile, timeline = dispatch_records(world, fp8, weights)
    cores = _METRICS["decode_profile"](profile, 0, fp8=fp8, weights=weights, world=world)
    trace = _DISPATCH["perfetto_trace"](
        cores, timeline, rank=0, world=world, scenario="cached", fp8=fp8, weights=weights, metadata={}
    )
    events = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    (incoming,) = [e for e in events if e["name"] == "Wait for incoming terminal flags"]
    assert (incoming["tid"], incoming["ts"], incoming["dur"]) == (8, 0.15, 0.02)
    assert any(e["name"] == "Submit Clos relay phase" for e in events) == (world > 8)
    assert any(e["name"] == "Scale wait for packets" for e in events) == fp8
    assert any(e["name"] == "Weight unpack and expand" for e in events) == weights
    if fp8:
        timeline[33][81] = 0
        with pytest.raises(ValueError, match="Invalid Scale source"):
            _DISPATCH["perfetto_trace"](
                cores, timeline, rank=0, world=world, scenario="cached", fp8=fp8, weights=weights, metadata={}
            )


def test_combine_final_drain_and_core_timeline_share_rank_origin():
    event = dict(
        core=32,
        kind="final_reduce",
        group=0,
        chunk=0,
        token_begin=0,
        token_end=64,
        peer=None,
        rank=0,
        window_end=0,
        times_ticks=dict(Begin=200, WaitBegin=160, Ready=190, WorkBegin=210, FinalDrainBegin=270, WorkEnd=290, End=300),
        counters=dict(Tokens=1),
    )
    trace = _COMBINE["perfetto_trace"](
        dict(
            schema_version=2,
            ticks_per_us=1000,
            precision_checked=True,
            kernel="combine_profile_kernel",
            rank=0,
            tokens=64,
            world_size=32,
            source_sha256="fixture",
            events=[event],
            note="fixture",
            core_phases=[dict(core=32, role="gateway", phases=[("Combine kernel", 100, 350)])],
        ),
        "fixture.json",
    )
    events = {e["name"]: e for e in trace["traceEvents"] if e["ph"] == "X"}
    assert events["Combine kernel"]["ts"] == 0
    assert events["final_reduce | load, reduce and issue stores"]["dur"] == 0.06
    drain = events["final_reduce | drain input and output banks"]
    assert (drain["ts"], drain["dur"]) == (0.17, 0.02)
