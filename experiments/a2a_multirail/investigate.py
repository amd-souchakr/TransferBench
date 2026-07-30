#!/usr/bin/env python3
"""Investigate why the 8-GPU host relay gives <10% speedup.

Tests two hypotheses:
  H1 - D2H:H2D stream provisioning ratio (does 1:1 starve a direction?).
  H2 - submission/sync overhead (does bigger transfer size / sub-iterations recover it?).

For the alltoall RELAY, each GPU must move the SAME bytes UP (D2H, send) and DOWN
(H2D, recv) over its one PCIe link, so the usable relay rate is min(D2H, H2D). We sweep
the stream split and report that min, both standalone (PCIe ceiling) and under a
concurrent full 8-way xGMI a2a (the real scenario).
"""
import os, re, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
TB = os.path.join(HERE, "..", "..", "TransferBench")
GPUS = list(range(8))
ROW = re.compile(r"Transfer\s+\d+\s*[│|]\s*([\d.]+)\s*GB/s\s*[│|]\s*([\d.]+)\s*ms.*?([GPCF]\d)\s*->\s*D\d+.*?->\s*([GPCF]\d)")


def run(transfers, env=None, subiter=1):
    """transfers: list of (src,exe,dst,se,bytes). Returns list of (bw,ms,kind)."""
    trips = " ".join(f"({s}->{e}->{d} {se} {b})" for (s, e, d, se, b) in transfers)
    with tempfile.NamedTemporaryFile("w", suffix=".cfg", delete=False, dir="/tmp") as f:
        f.write(f"-{len(transfers)} {trips}\n")
        path = f.name
    e = dict(os.environ, GPU_MAX_HW_QUEUES="24")
    if env:
        e.update(env)
    out = subprocess.run([TB, path], capture_output=True, text=True, env=e).stdout
    os.unlink(path)
    res = []
    for ln in out.splitlines():
        m = ROW.search(ln)
        if m:
            s, d = m.group(3)[0], m.group(4)[0]
            kind = "D2D" if s == "G" and d == "G" else ("D2H" if s == "G" else "H2D")
            res.append((float(m.group(1)), float(m.group(2)), kind))
    return res


def agg(res, kind):
    return sum(b for (b, _, k) in res if k == kind)


def d2d_lanes(nbytes):
    return [(f"G{i}", f"D{i}", f"G{j}", 1, nbytes) for i in GPUS for j in GPUS if i != j]


def relay_lanes(kd2h, kh2d, per_dir):
    """Each GPU moves per_dir bytes UP split over kd2h streams and per_dir DOWN over kh2d."""
    t = []
    for i in GPUS:
        bu = (per_dir // kd2h) // 4 * 4
        bd = (per_dir // kh2d) // 4 * 4
        t += [(f"G{i}", f"D{i}", f"P{i}", 1, bu) for _ in range(kd2h)]
        t += [(f"P{i}", f"D{i}", f"G{i}", 1, bd) for _ in range(kh2d)]
    return t


PER = 268435456  # 256 MiB per direction per GPU

print("=== H1: D2H:H2D stream ratio sweep (per-GPU 256MiB each direction) ===")
print(f"{'kD2H:kH2D':>10}{'PCIe-only D2H':>15}{'H2D':>8}{'min/GPU':>9}   {'+xGMI D2D':>10}{'D2H':>7}{'H2D':>7}{'min/GPU':>9}{'xGMIkept':>9}")
d2d_base = None
for kd2h, kh2d in [(1,1),(2,1),(3,1),(2,2),(3,3),(4,2),(4,4),(6,2)]:
    solo = run(relay_lanes(kd2h, kh2d, PER))
    d2h_s, h2d_s = agg(solo, "D2H"), agg(solo, "H2D")
    both = run(d2d_lanes(PER) + relay_lanes(kd2h, kh2d, PER))
    d2d_b, d2h_b, h2d_b = agg(both, "D2D"), agg(both, "D2H"), agg(both, "H2D")
    if d2d_base is None:
        d2d_base = agg(run(d2d_lanes(PER)), "D2D")
    print(f"{f'{kd2h}:{kh2d}':>10}{d2h_s:>15.0f}{h2d_s:>8.0f}{min(d2h_s,h2d_s)/8:>9.1f}   "
          f"{d2d_b:>10.0f}{d2h_b:>7.0f}{h2d_b:>7.0f}{min(d2h_b,h2d_b)/8:>9.1f}{d2d_b/d2d_base:>9.3f}")

print(f"\n(xGMI D2D baseline aggregate = {d2d_base:.0f} GB/s, per-GPU = {d2d_base/8:.0f})")
print("relay usable send/GPU = min(D2H,H2D)/8 under +xGMI; max offload speedup = 1 + that/(xGMI/GPU)")

print("\n=== H2: submission/sync overhead — sweep transfer size & sub-iterations (best ratio 1:1) ===")
print(f"{'bytes/dir':>11}{'subiter':>8}{'D2H/GPU':>9}{'H2D/GPU':>9}{'xGMIkept':>9}")
for per, si in [(67108864,1),(268435456,1),(1073741824,1),(268435456,4)]:
    both = run(d2d_lanes(per) + relay_lanes(1,1,per), env={"NUM_SUBITERATIONS": str(si)}, subiter=si)
    d2d_b, d2h_b, h2d_b = agg(both,"D2D"), agg(both,"D2H"), agg(both,"H2D")
    base = agg(run(d2d_lanes(per)), "D2D")
    print(f"{per:>11}{si:>8}{d2h_b/8:>9.1f}{h2d_b/8:>9.1f}{d2d_b/base:>9.3f}")
