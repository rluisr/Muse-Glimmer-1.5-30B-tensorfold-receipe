import collections
import json
import sqlite3
import sys
from pathlib import Path


def profile(db):
    con = sqlite3.connect(db)
    cur = con.execute(
        "select k.start,k.end,k.gridX,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start"
    )
    pair = db.stem.endswith("-pair")
    calls = []
    for a, b, n, name in cur:
        if name == "tf_mg_embed_lookup":
            new_call = not calls
            if calls and n > 32:
                if pair:
                    new_call = sum(x > 32 for x, _ in calls[-1]) >= 2
                else:
                    new_call = 0 < calls[-1][-1][0] <= 32
            if new_call:
                calls.append([])
            calls[-1].append((n, []))
        elif name == "init_block" and calls and calls[-1][-1][0] > 32:
            # The first draft begins after prefill and has no target rows of its own.
            calls[-1].append((0, []))
        if calls:
            calls[-1][-1][1].append((name, a, b))
    labels = ["pair"] if pair else ["short", "long"]
    assert len(calls) == len(labels) * 2

    def cut(after, kernel):
        # HtoD submits the token IDs; the first draft instead starts with a kernel launch.
        # init_block is launched through the CUDA Runtime even in traces that
        # otherwise use the driver API, so both names must match.
        return con.execute(
            "select min(r.start) from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id "
            "where r.start>? and r.start<? and (s.value like 'cuMemcpyHtoD%' or s.value like 'cuLaunchKernel%'"
            " or s.value like 'cudaLaunchKernel%')",
            (after, kernel),
        ).fetchone()[0] or kernel

    report = {}
    measured = calls[len(labels) :]
    for i, (label, call) in enumerate(zip(labels, measured)):
        rows = sum(n for n, k in call if n > 32)
        if label == "pair":
            assert 796 <= rows <= 806
        else:
            assert rows == (400 if label == "short" else 3688)
        prev = calls[len(labels) + i - 1][-1][1][-1][2]
        last = call[-1][1][-1][2]
        if i + 1 < len(measured):
            stop = cut(last, measured[i + 1][0][1][0][1])
        else:
            stop = con.execute(
                "select max(end) from CUPTI_ACTIVITY_KIND_MEMCPY where start>? and copyKind=2", (last,)
            ).fetchone()[0] or last
        phases = {"prefill": [], "decode": []}
        runs = []
        for n, ks in call:
            phase = "prefill" if n > 32 else "decode"
            first = ks[0][1]
            end = ks[-1][2]
            if not runs or runs[-1][0] != phase:
                runs.append([phase, first, end, cut(prev, first)])
            else:
                runs[-1][2] = end
            phases[phase].append((n, ks))
            prev = end
        intervals_by_phase = {"prefill": [], "decode": []}
        for j, (phase, first, end, lo) in enumerate(runs):
            hi = runs[j + 1][3] if j + 1 < len(runs) else stop
            intervals_by_phase[phase].append((lo, hi))
        for phase, steps in phases.items():
            intervals = intervals_by_phase[phase]
            where = " or ".join("(start>=? and start<?)" for _ in intervals)
            bounds = [t for interval in intervals for t in interval]
            rows = [n for n, _ in steps if n]
            times = collections.Counter()
            total = 0
            for n, ks in steps:
                for name, a, b in ks:
                    times[name] += (b - a) / 1e6
                    total += 1
            ms = sum(times.values())
            api = dict(
                con.execute(
                    "select s.value,round(sum(end-start)/1e6,3) from CUPTI_ACTIVITY_KIND_RUNTIME k "
                    f"join StringIds s on k.nameId=s.id where {where} group by 1 order by 2 desc limit 8",
                    bounds,
                )
            )
            copies = list(
                con.execute(
                    "select copyKind,count(*),sum(bytes),round(sum(end-start)/1e6,4) "
                    f"from CUPTI_ACTIVITY_KIND_MEMCPY where {where} group by 1",
                    bounds,
                )
            )
            span = sum(end - first for p, first, end, _ in runs if p == phase)
            report[label + "_" + phase] = {
                "rows": rows,
                "count": total,
                "span_ms": round(span / 1e6, 3),
                "gpu_ms": round(ms, 3),
                "kernel_ms": {name: round(t, 4) for name, t in times.most_common()},
                "cpu_api_ms": api,
                "memcpy": copies,
            }
            print(
                db.stem,
                label,
                phase,
                len(rows),
                round(ms / len(rows), 2),
                [
                    (name[:28], round(t / len(rows), 2), round(100 * t / ms, 1))
                    for name, t in times.most_common(8)
                ],
            )
    return report


if __name__ == "__main__":
    p = [Path(v) for v in sys.argv[1:]]
    out = {d.stem: profile(d) for d in p}
    Path("profiles.json").write_text(json.dumps(out, indent=2) + "\n")
