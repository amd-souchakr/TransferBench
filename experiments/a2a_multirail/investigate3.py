#!/usr/bin/env python3
"""Fine offload-fraction sweep at 1 relay stream/direction to find the TRUE best
completion-time speedup at 8 GPUs, and report the implied wall-clock relay rate."""
import os, re, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
TB = os.path.join(HERE, "..", "..", "TransferBench")
GPUS = list(range(8)); BASE = 268435456
ROW = re.compile(r"Transfer\s+\d+\s*[│|]\s*([\d.]+)\s*GB/s\s*[│|]\s*([\d.]+)\s*ms\s*[│|]\s*(\d+)\s*bytes.*?([GPCF]\d)\s*->\s*D\d+.*?->\s*([GPCF]\d)")


def run(transfers):
    trips = " ".join(f"({s}->{e}->{d} {se} {b})" for (s, e, d, se, b) in transfers)
    with tempfile.NamedTemporaryFile("w", suffix=".cfg", delete=False, dir="/tmp") as f:
        f.write(f"-{len(transfers)} {trips}\n"); path = f.name
    out = subprocess.run([TB, path], capture_output=True, text=True,
                         env=dict(os.environ, GPU_MAX_HW_QUEUES="24")).stdout
    os.unlink(path)
    lanes = []
    for ln in out.splitlines():
        m = ROW.search(ln)
        if m:
            s, d = m.group(4)[0], m.group(5)[0]
            k = "D2D" if s == "G" and d == "G" else ("D2H" if s == "G" else "H2D")
            lanes.append((float(m.group(2)), int(m.group(3)), k))
    return lanes


def maxms(lanes, kinds): return max((ms for (ms,_,k) in lanes if k in kinds), default=0)

base = run([(f"G{i}", f"D{i}", f"G{j}", 1, BASE) for i in GPUS for j in GPUS if i != j])
c0 = maxms(base, ("D2D",))
print(f"D2D-only completion = {c0:.2f} ms\n")
print(f"{'f':>6}{'compl ms':>9}{'D2D tail':>9}{'relay tail':>11}{'relay wallBW/GPU':>17}{'speedup':>9}")
for f in (0.02, 0.04, 0.06, 0.08, 0.10):
    xgmi = int((1 - f) * BASE) // 4 * 4
    per_dir = int(f * 7 * BASE) // 4 * 4
    t = [(f"G{i}", f"D{i}", f"G{j}", 1, xgmi) for i in GPUS for j in GPUS if i != j]
    for i in GPUS:
        t += [(f"G{i}", f"D{i}", f"P{i}", 1, per_dir)]
        t += [(f"P{i}", f"D{i}", f"G{i}", 1, per_dir)]
    lanes = run(t)
    comp = maxms(lanes, ("D2D", "D2H", "H2D"))
    dtail = maxms(lanes, ("D2D",)); rtail = maxms(lanes, ("D2H", "H2D"))
    relaybw = per_dir / (rtail/1e3) / 1e9 if rtail else 0
    print(f"{f:>6.2f}{comp:>9.2f}{dtail:>9.2f}{rtail:>11.2f}{relaybw:>17.1f}{c0/comp:>9.3f}")
