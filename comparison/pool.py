"""pool.run(fn, jobs, out): fn(job) -> list of dict rows, 4 single-threaded processes, rows appended to out as they come"""
import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'solver'))
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import multiprocessing as mp, csv, sys, time
def run(fn, jobs, out, cols, workers=4):
    t = time.time(); f = open(out, 'w', newline=''); w = csv.DictWriter(f, cols); w.writeheader(); n = 0
    with mp.get_context('spawn').Pool(workers) as p:
        for rows in p.imap_unordered(fn, jobs):
            w.writerows(rows); f.flush(); n += 1
            if n % 50 == 0: print(out, n, '/', len(jobs), f'{time.time() - t:.0f}s', flush=True)
    print(out, 'done', f'{time.time() - t:.0f}s', flush=True)
