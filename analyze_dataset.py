import os
from collections import defaultdict

root = "D:/archive/Blood cell Cancer [ALL]"
file_list = r"C:\Users\prate\.claude\projects\D--hemoscan\797ae61c-7a25-43ef-b6fa-6e8767515d41\tool-results\bicecrzvz.txt"

stats = defaultdict(lambda: {'count': 0, 'total': 0, 'min': None, 'max': 0})
samples = defaultdict(list)

with open(file_list, 'r', encoding='utf-8') as f:
    for line in f:
        fp = line.strip()
        if not fp:
            continue
        rel = os.path.relpath(fp, root)
        cls = rel.split(os.sep)[0]
        sz = os.path.getsize(fp)
        s = stats[cls]
        s['count'] += 1
        s['total'] += sz
        s['min'] = sz if s['min'] is None else min(s['min'], sz)
        s['max'] = max(s['max'], sz)
        if len(samples[cls]) < 3:
            samples[cls].append((fp, sz))

grand_total = 0
grand_count = 0
for cls in sorted(stats):
    s = stats[cls]
    avg = s['total'] // s['count']
    grand_total += s['total']
    grand_count += s['count']
    print("CLASS: " + repr(cls))
    print("  count: " + str(s['count']))
    print("  total bytes: " + str(s['total']))
    print("  min bytes: " + str(s['min']))
    print("  max bytes: " + str(s['max']))
    print("  avg bytes: " + str(avg))
    print("  sample (path, bytes):")
    for fp, sz in samples[cls]:
        print("    " + fp + " " + str(sz))

print("GRAND TOTAL count: " + str(grand_count))
print("GRAND TOTAL bytes: " + str(grand_total))
