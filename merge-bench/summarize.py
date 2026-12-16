"""Summarize an ab.sh output directory: medians, spreads, instruction counts, top frames and
the keep rule.

    python3 summarize.py OUT
    python3 summarize.py --executable < cargo-json    # the merge_bench binary of a build

Spread is (slowest - fastest) / median over the runs of one side.

The keep rule: on S1, the median merge wall time improves by more than the larger spread of the
two sides, and the instruction count falls; and no other shape, and no query p50 or p99, gets
worse by more than the larger spread of its two sides.
"""

import json
import os
import re
import statistics
import sys


def executable():
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("reason") == "compiler-artifact" and msg.get("target", {}).get("name") == "merge_bench":
            if msg.get("executable"):
                print(msg["executable"])
                return


def parse_result(line):
    return dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)


def read_stat(path):
    counts = {}
    if not os.path.exists(path):
        return counts
    for line in open(path):
        parts = line.strip().split(",")
        if len(parts) < 3 or line.startswith("#"):
            continue
        try:
            value = float(parts[0])
        except ValueError:
            continue
        counts[parts[2]] = value
    return counts


def spread(values):
    med = statistics.median(values)
    return (max(values) - min(values)) / med if med else 0.0


class Side:
    def __init__(self):
        self.walls = []
        self.cpus = []
        self.instructions = []
        self.queries = {}  # kind -> {"p50": [...], "p99": [...]}


def load(out):
    shapes = {}
    pattern = re.compile(r"^(?P<shape>[A-Za-z0-9]+)\.(?P<side>base|patch)\.(?P<run>\d+)\.log$")
    for name in sorted(os.listdir(out)):
        m = pattern.match(name)
        if not m:
            continue
        side = shapes.setdefault(m["shape"], {}).setdefault(m["side"], Side())
        for line in open(os.path.join(out, name)):
            if not line.startswith("RESULT"):
                continue
            r = parse_result(line)
            if r.get("mode") == "merge" and m["shape"] != "query":
                side.walls.append(float(r["wall_s"]))
                side.cpus.append(float(r["cpu_s"]))
            elif r.get("mode") == "query":
                q = side.queries.setdefault(r["kind"], {"p50": [], "p99": []})
                q["p50"].append(float(r["p50_us"]))
                q["p99"].append(float(r["p99_us"]))
        stat = read_stat(os.path.join(out, name[: -len(".log")] + ".stat"))
        ins = next((v for k, v in stat.items() if k.startswith("instructions")), None)
        if ins is not None:
            side.instructions.append(ins)
    return shapes


def fmt_stat(values, unit):
    if not values:
        return "n/a"
    return f"{statistics.median(values):.3f} {unit} (spread {spread(values) * 100:.1f} %, n={len(values)})"


def top_frames(out, shape, side, n=8):
    path = os.path.join(out, f"{shape}.{side}.top.txt")
    if not os.path.exists(path):
        return []
    frames = []
    for line in open(path):
        line = line.strip()
        m = re.match(r"^([\d.]+)%\s+(\S+)\s+\[.\]\s+(.*?)\s*(-\s+-\s*)?$", line)
        if m:
            symbol = m[3] if not m[3].startswith("0x") else f"{m[2]} {m[3]}"
            frames.append(f"{float(m[1]):5.1f} %  {symbol[:110]}")
        if len(frames) >= n:
            break
    return frames


def compare(name, base, patch, lower_is_better=True):
    """Returns (delta fraction, allowed spread, worse?) of patch against base medians."""
    b, p = statistics.median(base), statistics.median(patch)
    allowed = max(spread(base), spread(patch))
    delta = (p - b) / b if b else 0.0
    worse = delta > allowed
    return delta, allowed, worse


def main(out):
    shapes = load(out)
    readme = os.path.join(out, "README.txt")
    if os.path.exists(readme):
        print(open(readme).read().rstrip())
        print()
    verdict = []
    for shape in sorted(shapes, key=lambda s: (s == "query", s)):
        sides = shapes[shape]
        print(f"== {shape}")
        for side_name in ("base", "patch"):
            side = sides.get(side_name)
            if not side:
                continue
            print(f"  {side_name}")
            if side.walls:
                print(f"         wall {fmt_stat(side.walls, 's')}")
                print(f"         cpu  {fmt_stat(side.cpus, 's')}")
            if side.instructions:
                med = statistics.median(side.instructions)
                print(f"         instructions:u {med:.4g} (spread {spread(side.instructions) * 100:.2f} %)")
            for kind, q in sorted(side.queries.items()):
                print(
                    f"         {kind:8} p50 {fmt_stat(q['p50'], 'us')}; p99 {fmt_stat(q['p99'], 'us')}"
                )
            frames = top_frames(out, shape, side_name)
            if frames:
                print("         top CPU frames:")
                for f in frames:
                    print(f"           {f}")
        hashes = [os.path.join(out, f"{shape}.{s}.hash") for s in ("base", "patch")]
        if all(os.path.exists(h) for h in hashes):
            same = open(hashes[0]).read() == open(hashes[1]).read()
            print(f"  merged files: {'the same' if same else 'DIFFERENT'}")
            if not same:
                verdict.append(f"{shape}: the merged files differ from the base")
        if "base" in sides and "patch" in sides:
            base, patch = sides["base"], sides["patch"]
            if base.walls and patch.walls:
                delta, allowed, worse = compare(shape, base.walls, patch.walls)
                ins = ""
                ins_fell = None
                if base.instructions and patch.instructions:
                    bi, pi = statistics.median(base.instructions), statistics.median(patch.instructions)
                    ins_fell = pi < bi
                    ins = f", instructions {(pi - bi) / bi * 100:+.2f} %"
                print(f"  patch vs base: wall {delta * 100:+.2f} % (larger spread {allowed * 100:.1f} %){ins}")
                if shape == "S1":
                    gain = -delta
                    ok = gain > allowed and ins_fell is True
                    verdict.append(
                        f"S1: {'PASS' if ok else 'FAIL'} (gain {gain * 100:.2f} % vs spread {allowed * 100:.1f} %,"
                        f" instructions {'fell' if ins_fell else 'did not fall'})"
                    )
                elif worse:
                    verdict.append(f"{shape}: FAIL (wall {delta * 100:+.2f} % > spread {allowed * 100:.1f} %)")
                else:
                    verdict.append(f"{shape}: ok (wall {delta * 100:+.2f} %, spread {allowed * 100:.1f} %)")
            for kind in sorted(set(base.queries) & set(patch.queries)):
                for pct in ("p50", "p99"):
                    delta, allowed, worse = compare(kind, base.queries[kind][pct], patch.queries[kind][pct])
                    print(f"  patch vs base: {kind} {pct} {delta * 100:+.2f} % (larger spread {allowed * 100:.1f} %)")
                    if worse:
                        verdict.append(f"query {kind} {pct}: FAIL ({delta * 100:+.2f} % > {allowed * 100:.1f} %)")
        print()
    if verdict:
        print("== keep rule")
        for v in verdict:
            print(f"  {v}")
        if any("FAIL" in v or "DIFFERENT" in v or "differ" in v for v in verdict):
            print("  => DROP (or explain)")
        elif any(v.startswith("S1: PASS") for v in verdict):
            print("  => KEEP")
        else:
            print("  => no S1 run: the rule needs S1")


if __name__ == "__main__":
    if sys.argv[1:] == ["--executable"]:
        executable()
    elif len(sys.argv) == 2:
        main(sys.argv[1])
    else:
        print(__doc__)
        sys.exit(2)
