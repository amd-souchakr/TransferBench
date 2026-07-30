#!/usr/bin/env python3
"""Ground-truth: does multi-stream relay give real alltoall completion speedup at 8 GPUs?
Rebuilds the fixed-payload offload config with S relay streams per direction and the
matching offload fraction f, then compares completion time vs D2D-only."""
import os, re, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
TB = os.path.join(HERE, "..", "..", "TransferBench")
GPUS = list(range(8))
BASE = 268435456
XGMI_PER_GPU = 409.0
RELAY_PER_GPU = {1: 35.8, 2: 52.1, 4: 71.1}     # measured min(D2H,H2D)/GPU under +xGMI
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
            lanes.append((float(m.group(2)), int(m.group(3)), k))   # (ms, bytes, kind)
    return lanes


def summarize(tag, lanes):
    completion = max(ms for (ms, _, _) in lanes)
    useful = sum(b for (ms, b, k) in lanes if k in ("D2D", "H2D"))
    eff = useful / (completion / 1e3) / 1e9
    print(f"  {tag:<16} completion={completion:6.2f} ms  eff_a2a={eff:7.1f} GB/s")
    return completion


base = run([(f"G{i}", f"D{i}", f"G{j}", 1, BASE) for i in GPUS for j in GPUS if i != j])
print("D2D-only baseline:")
c0 = summarize("D2D-only", base)
print()
for S in (1, 2, 4):
    relay = RELAY_PER_GPU[S]
    f = relay / (relay + XGMI_PER_GPU)
    xgmi = int((1 - f) * BASE) // 4 * 4
    per_dir = int(f * 7 * BASE)
    bstream = (per_dir // S) // 4 * 4
    t = [(f"G{i}", f"D{i}", f"G{j}", 1, xgmi) for i in GPUS for j in GPUS if i != j]
    for i in GPUS:
        t += [(f"G{i}", f"D{i}", f"P{i}", 1, bstream) for _ in range(S)]
        t += [(f"P{i}", f"D{i}", f"G{i}", 1, bstream) for _ in range(S)]
    lanes = run(t)
    print(f"multi-rail S={S} streams/dir (f={f:.3f}):")
    c = summarize(f"S={S}", lanes)
    print(f"    -> speedup vs D2D-only: {c0/c:.3f}x\n")
