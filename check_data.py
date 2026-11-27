"""Check time,x,y logs without inferring unrecorded tracking references."""
import argparse,csv,math
from pathlib import Path


def inspect(path,strict_time=False):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        r=csv.DictReader(f)
        if r.fieldnames!=['time','x','y']:raise ValueError(f'Unexpected CSV columns: {path}')
        rows=[tuple(float(row[k]) for k in r.fieldnames) for row in r]
    if len(rows)<2:raise ValueError('At least two samples required')
    if not all(math.isfinite(v) for row in rows for v in row):raise ValueError('Nonfinite data')
    if strict_time and not all(b[0]>a[0] for a,b in zip(rows,rows[1:])):
        raise ValueError('Time must increase strictly; segment/reset the recording before temporal analysis')
    return len(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',nargs='?',default='data/trajectories')
    p.add_argument('--strict-time',action='store_true');a=p.parse_args()
    files=list(Path(a.directory).rglob('*.csv'))
    if not files:raise SystemExit('No CSV files found')
    for f in files:print(f,inspect(f,a.strict_time))
