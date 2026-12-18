#!/usr/bin/env python3
"""Parallel Range downloader (curl per 4MB chunk) for flaky/ throttled URLs."""
import concurrent.futures
import os
import subprocess
import sys
import time

url = sys.argv[1]
out = sys.argv[2]
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
head = subprocess.run(['timeout', '20', 'curl', '-sI', '--http1.1', url],
                      capture_output=True, text=True).stdout
total = None
for line in head.splitlines():
    if line.lower().startswith('content-length:'):
        total = int(line.split(':')[1].strip())
assert total, head
CH = 4 * 1024 * 1024
parts_dir = out + '.parts'
os.makedirs(parts_dir, exist_ok=True)
chunks = [(i, min(i * CH, total - 1), min((i + 1) * CH, total) - 1)
          for i in range((total + CH - 1) // CH)]


def get(ch):
    i, s, e = ch
    p = os.path.join(parts_dir, f'{i:04d}')
    want = e - s + 1
    if os.path.exists(p) and os.path.getsize(p) == want:
        return i
    for attempt in range(8):
        subprocess.run(['timeout', '70', 'curl', '-s', '--http1.1', '--max-time', '60',
                        '-r', f'{s}-{e}', '-o', p, url], capture_output=True)
        if os.path.exists(p) and os.path.getsize(p) == want:
            return i
        time.sleep(1 + attempt)
    raise RuntimeError(f'chunk {i} failed')


t0 = time.time()
done = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
    for i in ex.map(get, chunks):
        done += 1
        if done % 8 == 0:
            print(f'{done}/{len(chunks)} chunks {time.time() - t0:.1f}s', flush=True)
with open(out, 'wb') as fo:
    for i in range(len(chunks)):
        with open(os.path.join(parts_dir, f'{i:04d}'), 'rb') as fi:
            fo.write(fi.read())
print('DONE', out, os.path.getsize(out), f'{time.time() - t0:.1f}s')
