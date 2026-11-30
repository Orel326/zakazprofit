"""Pre-holdout research only. Frozen initial trial grid; no live interfaces."""
import argparse
import json
from pathlib import Path
from statistics import median
from datetime import datetime, timezone
from .replay_execution import Ledger, DAY
from .replay_signals import signals, relative_targets

TRIALS = [('cash', 0), ('hold', 10)] + [(s,k) for s in ('regime','shock','volume_breakout') for k in (2,5,10)] + [('relative_strength',k) for k in (3,5)]
START = 1635724800000
DEV_END = 1698796800000
SELECTION_END = 1761955200000

def replay(data, start, end, strategy, slots, fee=.001, slip=.001):
    ledger = Ledger(10000., fee, slip)
    names = list(data)
    ages = {}
    equity = [10000.]
    peak = 10000.
    dd = 0.
    rejected = 0
    for day in range(start,end,DAY):
        prev = day-DAY
        rows = {s:data[s].get(day) for s in names}
        flags = {s:signals(data[s],data['BTCUSDT'],prev) for s in names} if strategy not in ('cash','hold') else {}
        held = set(ledger.positions)
        target = set(held)
        if strategy == 'hold':
            target = set(names[:slots])
        elif strategy == 'relative_strength':
            ranked = relative_targets({s:f['relative_strength'] for s,f in flags.items()},prev,slots)
            if ranked is not None:
                target = set(ranked)
        elif strategy != 'cash':
            cohort = names[:slots]
            for s in cohort:
                f = flags[s]
                if s in held:
                    exit_now = (strategy=='regime' and f['regime'] is False) or (strategy=='shock' and day-ages[s]>=5*DAY) or (strategy=='volume_breakout' and f['exit_breakout'] is True)
                    if exit_now:
                        target.discard(s)
                elif f[strategy] is True:
                    target.add(s)
        for s in sorted(held-target):
            if rows[s] is None:
                rejected += 1
                continue
            ledger.execute(s,prev,rows[s],-ledger.positions[s][0])
            ages.pop(s,None)
        for s in sorted(target-set(ledger.positions)):
            if rows[s] is None or data[s].get(prev) is None:
                rejected += 1
                continue
            # Fixed initial capital sleeve, no compounding or leverage.
            budget = min(ledger.cash*.999999,10000./slots)
            if budget <= 1e-8 or len(ledger.positions)>=slots:
                continue
            qty = budget/(rows[s][1]*(1+slip)*(1+fee))
            ledger.execute(s,prev,rows[s],qty)
            ages[s]=day
        value = ledger.equity(day,rows)
        equity.append(value)
        peak=max(peak,value)
        dd=max(dd,1-value/peak)
    pnls=[t['realized_pnl'] for t in ledger.trades if t['realized_pnl'] is not None]
    loss=-sum(p for p in pnls if p<0)
    gains=sum(p for p in pnls if p>0)
    windows=[equity[i]/equity[i-90]-1 for i in range(90,len(equity),90)]
    return dict(net_return=equity[-1]/equity[0]-1,max_drawdown=dd,
                profit_factor=gains/loss if loss else None,closed_trades=len(pnls),
                fills=len(ledger.trades),costs=ledger.costs,rejected=rejected,
                median_90d=median(windows) if windows else None,windows_90d=windows,
                open_positions=len(ledger.positions))

def run(folder,phase):
    manifest=json.loads((folder/'manifest.json').read_text())
    if manifest['phase']!=phase or manifest['end_exclusive'] not in ('2023-11-01','2025-11-01'):
        raise ValueError('unexpected phase')
    from .replay_history import SYMBOLS
    data={s:{r[0]:r for r in json.loads((folder/(s+'.json')).read_text())} for s in SYMBOLS}
    end=DEV_END if phase=='development' else SELECTION_END
    start=START+200*DAY if phase=='development' else DEV_END
    if any(t>=end for rows in data.values() for t in rows):
        raise ValueError('future data present')
    # Independent calendar-quarter folds, each starting in cash.
    folds = []
    if phase == 'selection':
        for year in (2023, 2024, 2025):
            for month in (2, 5, 8, 11):
                a = int(datetime(year, month, 1, tzinfo=timezone.utc).timestamp()*1000)
                m = month + 3
                z = int(datetime(year + (m > 12), (m-1)%12+1, 1, tzinfo=timezone.utc).timestamp()*1000)
                if DEV_END <= a and z <= SELECTION_END:
                    folds.append((a,z))
        assert len(folds) == 8
    results=[]
    for strategy,slots in TRIALS:
        for multiplier in (1,2):
            row=dict(strategy=strategy,slots=slots,cost_multiplier=multiplier)
            try:
                row.update(replay(data,start,end,strategy,slots,.001*multiplier,.001*multiplier))
                row['status']='complete'
                row['independent_folds'] = []
                for a,z in folds:
                    fold = dict(start=a,end_exclusive=z)
                    try:
                        fold.update(replay(data,a,z,strategy,slots,.001*multiplier,.001*multiplier))
                        fold['status']='complete'
                    except ValueError as exc:
                        fold.update(status='invalid',error=str(exc))
                    row['independent_folds'].append(fold)
            except ValueError as exc:
                row.update(status='invalid',error=str(exc))
            results.append(row)
    return dict(phase=phase,results=results,limitations=['Retrospective cohort; no verified listing dates','Initial fixed sleeves; correlation and EMA/ADX benchmarks pending','PF realized exits only; open inventory marked at close','Selection not used to tune this grid'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--phase',choices=['development','selection'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a.data,a.phase),indent=2,allow_nan=False))
