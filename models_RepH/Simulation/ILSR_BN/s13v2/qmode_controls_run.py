import csv, os, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qmode_controls as Q

REGIMES = Q.REGIMES; SEEDS = Q.SEEDS; OUT = Q.OUT; FIELDS = Q.FIELDS


def main():
    ts = [dict(kind='proto', d=d, amp=amp, noise=noise, seed=sd)
          for d in (8, 16, 32) for noise, amp in REGIMES for sd in SEEDS]
    ts += [dict(kind='pool', d=d, amp=amp, noise=noise, seed=sd)
           for d in (8, 16, 32) for noise, amp in REGIMES for sd in SEEDS]
    print(len(ts), 'control runs', flush=True)
    t0 = time.time()
    with open(OUT, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        with Pool(6) as pool:
            for k, r in enumerate(pool.imap_unordered(Q.work, ts), 1):
                w.writerow({f: r.get(f, '') for f in FIELDS}); f.flush()
                if k % 8 == 0:
                    print(f'{k}/{len(ts)} done, {(time.time()-t0)/60:.1f} min', flush=True)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
