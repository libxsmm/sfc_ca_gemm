#!/usr/bin/env python3
"""Map PEBS-sampled load addresses (perf script -F event,addr,weight) onto sfc_ca_gemm's A/B/C buffers.
Usage: miss_map.py gemm_stdout.txt perf_script.txt"""
import collections
import sys

bufs, cfg = [], {}
for line in open(sys.argv[1]):
    t = line.split()
    if line.startswith("BUF layer"):
        l = int(t[2])
        for name, a, s in ((t[3], t[4], t[5]), (t[6], t[7], t[8]), (t[9], t[10], t[11])):
            bufs.append((int(a, 16), int(s), name, l))
    elif line.startswith("BUFCFG"):
        cfg = {t[i]: int(t[i + 1]) for i in range(1, len(t) - 1, 2)}
bufs.sort()
blk = 32 * 32 * 2  # one 32x32 BF16 block
brc = cfg["brcount"]
panel = brc * blk  # A or B panel of one K round (round-major layout)


def find(addr):
    lo, hi = 0, len(bufs) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        b, s, n, l = bufs[mid]
        if addr < b:
            hi = mid - 1
        elif addr >= b + s:
            lo = mid + 1
        else:
            return n, l, addr - b
    return None


cnt = collections.Counter()
lat = collections.defaultdict(list)
line_in_panel = {"A": collections.Counter(), "B": collections.Counter()}
kblock = {"A": collections.Counter(), "B": collections.Counter()}
line_in_page = {"A": collections.Counter(), "B": collections.Counter(), "C": collections.Counter()}
line_in_blk = {"A": collections.Counter(), "B": collections.Counter()}
n_tot = 0
for line in open(sys.argv[2]):
    t = line.split()
    if len(t) < 2:
        continue
    try:
        addr = int(t[1], 16) if not t[1].startswith("0x") else int(t[1], 16)
        w = int(t[2]) if len(t) > 2 and t[2].isdigit() else 0
    except ValueError:
        continue
    n_tot += 1
    r = find(addr)
    if r is None:
        cnt["other"] += 1
        lat["other"].append(w)
        continue
    name, l, off = r
    cnt[name] += 1
    lat[name].append(w)
    line_in_page[name][(addr % 4096) // 64] += 1
    if name in ("A", "B"):
        p_off = off % panel
        line_in_panel[name][p_off // 64] += 1
        kblock[name][p_off // blk] += 1
        line_in_blk[name][(p_off % blk) // 64] += 1

print(f"samples {n_tot}: " + "  ".join(f"{k} {v} ({100.0 * v / max(1, n_tot):.1f}%, avg lat {sum(lat[k]) / max(1, len(lat[k])):.0f})" for k, v in cnt.most_common()))
print(f"panel = {brc} K-blocks x {blk} B = {panel} B = {panel // 64} lines, {panel // 4096} pages")
for m in ("A", "B"):
    n = sum(line_in_panel[m].values())
    if n == 0:
        continue
    kb = [kblock[m][i] for i in range(brc)]
    print(f"{m}: misses by K-block in panel (0..{brc - 1}): " + " ".join(f"{100.0 * x / n:.1f}" for x in kb))
    pg = [sum(line_in_page[m][i] for i in range(j, j + 8)) for j in range(0, 64, 8)]
    print(f"{m}: misses by line within 4KB page (8-line bins): " + " ".join(f"{100.0 * x / n:.1f}" for x in pg))
    bl = [sum(line_in_blk[m][i] for i in range(j, j + 4)) for j in range(0, 32, 4)]
    print(f"{m}: misses by line within 2KB block (4-line bins): " + " ".join(f"{100.0 * x / n:.1f}" for x in bl))
    first = sum(v for k, v in line_in_panel[m].items() if k < 16)
    print(f"{m}: first 16 lines of panel: {100.0 * first / n:.1f}%  first 2 lines of each page: "
          f"{100.0 * (line_in_page[m][0] + line_in_page[m][1]) / n:.1f}%")
nc = sum(line_in_page["C"].values())
if nc:
    pg = [sum(line_in_page["C"][i] for i in range(j, j + 8)) for j in range(0, 64, 8)]
    print("C: misses by line within 4KB page (8-line bins): " + " ".join(f"{100.0 * x / nc:.1f}" for x in pg))
