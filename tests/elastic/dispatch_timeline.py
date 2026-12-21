"""Export validated Dispatch AIV timestamps as Perfetto-compatible Chrome Trace JSON."""

import json


WORDS = 144
TICKS_PER_US = 1000


def perfetto_trace(cores, records, *, rank, world, scenario, fp8, weights, metadata):
    if len(cores) != 64 or len(records) != 64 or len({c["generation"] for c in cores}) != 1:
        raise ValueError("Expected 64 Dispatch AIV records from one invocation")
    origin = min(c["raw_ticks"][0] for c in cores)
    pid = rank + 1
    events = [dict(ph="M", pid=pid, tid=0, name="process_name", args=dict(name=f"Dispatch | rank {rank} | {scenario}"))]
    for core, (info, extra) in enumerate(zip(cores, records, strict=True)):
        words, role = info["raw_ticks"], info["role"]
        if len(extra) != WORDS or extra[15] != 1 or words[30] != 16:
            raise ValueError(f"Missing or unsupported Dispatch timeline on AIV {core}")
        tid = core + 1
        events.append(dict(ph="M", pid=pid, tid=tid, name="thread_name", args=dict(name=f"AIV {core:02d} | {role}")))
        events.append(dict(ph="M", pid=pid, tid=tid, name="thread_sort_index", args=dict(sort_index=tid)))
        start, end = words[0], words[7]
        phases = []

        def span(name, begin, finish, **args):
            if not start <= begin <= finish <= end:
                raise ValueError(f"Invalid Dispatch interval on AIV {core}: {name} ({begin}, {finish})")
            if finish > begin:
                phases.append((begin, finish, name, args))

        span("Dispatch kernel", start, end)
        span("Initialize kernel buffers", start, words[1])
        span("Initialize signals and publish addresses", words[2], words[3])
        if role == "fm":
            span("Wait for FM peer address", words[3], extra[1], peer=words[13])
            span("Load local send plan", extra[1], words[16])
            span("Submit FM relay rows", words[16], words[17], rows=words[20])
            span("Publish source ready", words[17], words[18])
            span("Submit FM direct rows", words[18], words[19], rows=words[21])
            span("Build forward cursors", words[4], extra[3])
            span("Scan ready sources and submit relays", extra[3], words[8], wqes=words[11], doorbells=words[12])
            span("Submit FM terminal SO", words[8], words[9])
            span("Wait for FM outgoing QP", words[9], extra[2])
            span("Publish FM completion", extra[2], words[10])
        elif role == "local_forward":
            span("Copy local rows and publish writer done", words[3], extra[4])
            if extra[5]:
                span("Join local writers and publish self ready", extra[4], extra[5])
            span("Build expansion cursors", words[4], extra[3])
            span("Scan ready sources and expand duplicates", extra[3], extra[6], rows=words[19])
            span("Drain local expansion stores", extra[6], words[5])
        elif role.startswith("clos_"):
            span("Initialize Clos queues and load send plan", words[3], words[8])
            span("Submit Clos relay phase", words[8], words[9])
            span("Submit Clos direct phase", words[9], words[10])
            span("Wait for Clos CQEs", words[10], words[11])
            span("Wait for relay-helper ACKs", words[11], words[12])
            span("Wait for Clos outgoing QPs", words[12], extra[7])
            span("Publish Clos completion", extra[7], words[13])
        elif role == "relay_helper":
            span("Monitor relay CQEs and publish ACKs", words[3], words[4])
            for owner, tick in enumerate(words[16:24]):
                if not words[3] <= tick <= words[4]:
                    raise ValueError(f"Invalid relay-helper timestamp for owner {owner}")
                events.append(
                    dict(
                        ph="I",
                        s="t",
                        pid=pid,
                        tid=tid,
                        cat="dispatch",
                        name="Relay helper ACK",
                        ts=(tick - origin) / TICKS_PER_US,
                        args=dict(owner=owner, aiv=core, rank=rank),
                    )
                )
        elif core >= 32:
            pipelines = []
            if weights:
                span("Weight setup and peer epoch wait", words[3], extra[8])
                span("Weight pack and send", extra[8], extra[9])
                pipelines.append(("Weight", 16, extra[9], extra[10]))
            if fp8:
                span("Scale setup and peer epoch wait", words[31], extra[11])
                span("Scale pack and send", extra[11], words[14])
                pipelines.append(("Scale", 80, words[14], words[15]))
            for label, offset, receive_begin, receive_end in pipelines:
                span(f"{label} receive and expand", receive_begin, receive_end)
                previous = receive_begin
                worker = core - 32
                owner = worker % world if label == "Scale" and world < 32 else worker
                for source in range(owner, world, 32):
                    if source == rank:
                        continue
                    index = offset + source // 32 * 4
                    peer, wait, ready, expand_end = extra[index : index + 4]
                    if peer != source or not previous <= wait <= ready <= expand_end <= receive_end:
                        raise ValueError(f"Invalid {label} source {source} timeline on AIV {core}")
                    span(f"{label} wait for packets", wait, ready, source_rank=peer)
                    span(f"{label} unpack and expand", ready, expand_end, source_rank=peer)
                    previous = expand_end
        span("Drain outgoing stores", words[6], extra[0])
        if core == 7:
            span("Wait for incoming terminal flags", extra[0], end, ep_size=world)

        # Synchronous slices on a track can nest but must never partially overlap.
        stack = []
        for begin, finish, name, args in sorted(phases, key=lambda p: (p[0], -p[1])):
            while stack and stack[-1] <= begin:
                stack.pop()
            if stack and finish > stack[-1]:
                raise ValueError(f"Overlapping Dispatch phases on AIV {core}: {name}")
            stack.append(finish)
            events.append(
                dict(
                    ph="X",
                    pid=pid,
                    tid=tid,
                    name=name,
                    cat="dispatch",
                    ts=(begin - origin) / TICKS_PER_US,
                    dur=(finish - begin) / TICKS_PER_US,
                    args=dict(rank=rank, aiv=core, role=role, **args),
                )
            )
    events.sort(key=lambda event: (event.get("ts", -1), -event.get("dur", 0)))
    return dict(
        traceEvents=events,
        displayTimeUnit="ns",
        otherData=dict(
            metadata,
            scenario=scenario,
            rank=rank,
            ep_size=world,
            ticks_per_us=TICKS_PER_US,
            time_origin_tick=origin,
            precision_checked=True,
            kernel="dispatch_profile_kernel",
            clock_scope="All AIVs in this rank use the same Ascend950 system counter. Device clocks are not aligned.",
            scope="Instrumented payload kernel. Notify, host time and stream barriers are outside these slices.",
            semantics="Send phases include local submission. Completion phases show where the device observed readiness.",
        ),
    )


def write_timeline(path, trace):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(trace, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
