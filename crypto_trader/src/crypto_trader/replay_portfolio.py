"""Pre-holdout research only. Frozen initial trial grid; no live interfaces."""
import argparse
import json
from pathlib import Path
from statistics import median, stdev
from math import sqrt, log
from datetime import datetime, timezone
from .replay_execution import Ledger, DAY
from .replay_signals import signals, relative_targets

TRIALS = [('cash', 0), ('hold', 10)] + [(s,k) for s in ('regime','shock','volume_breakout') for k in (2,5,10)] + [('relative_strength',k) for k in (3,5)]
TRIALS += [('regime_risk', 5)]  # One additional exploratory hypothesis; not independent validation.
TRIALS += [('ema_adx', k) for k in (2,5,10)]  # Fixed comparison only; not a new selection candidate.
START = 1635724800000
DEV_END = 1698796800000
SELECTION_END = 1761955200000

def ema_adx_benchmark(rows, day):
    """Fixed EMA20/50 and Wilder ADX14 >= 25; 200 contiguous daily bars.
    Seed EMA with SMA and Wilder sums with first 14 observations.
    No parameter search; missing history means unavailable.
    """
    from .replay_signals import window
    bars = window(rows, day, 200)
    if bars is None:
        return None
    closes = [r[4] for r in bars]
    def ema(n):
        value = sum(closes[:n])/n
        for price in closes[n:]:
            value += 2/(n+1)*(price-value)
        return value
    tr, plus, minus = [], [], []
    for a,b in zip(bars,bars[1:]):
        up, down = b[2]-a[2], a[3]-b[3]
        tr.append(max(b[2]-b[3],abs(b[2]-a[4]),abs(b[3]-a[4])))
        plus.append(up if up > max(0,down) else 0.)
        minus.append(down if down > max(0,up) else 0.)
    t,p,m = (sum(x[:14]) for x in (tr,plus,minus))
    dx = []
    for i in range(13,len(tr)):
        if i > 13:
            t,p,m = (v-v/14+x[i] for v,x in zip((t,p,m),(tr,plus,minus)))
        dx.append(100*abs(p-m)/(p+m) if t > 0 and p+m > 0 else 0.)
    adx = sum(dx[:14])/14
    for value in dx[14:]:
        adx += (value-adx)/14
    return ema(20) > ema(50) and p > m and adx >= 25


def check_ema_adx_benchmark():
    for slope, expected in ((1,True),(-1,False),(0,False)):
        rows = {i*DAY:(i*DAY,300+slope*i,301+slope*i,
                       299+slope*i,300+slope*i,100) for i in range(200)}
        day = 199*DAY
        if ema_adx_benchmark(rows,day) != expected:
            raise AssertionError('EMA/ADX trend fixture')
        rows[day+DAY] = (day+DAY,1,10000,1,10000,100)
        if ema_adx_benchmark(rows,day) != expected:
            raise AssertionError('EMA/ADX future leakage')
        del rows[day-DAY]
        if ema_adx_benchmark(rows,day) is not None:
            raise AssertionError('EMA/ADX gap fixture')


def risk_scale(data, target, prev, slots):
    """60 synchronized daily returns; covariance via equal-sleeve return series.

    Fixed 15% annualized volatility budget, no leverage. Missing history blocks entry.
    """
    if not target:
        return 0.
    series = []
    for i in range(60, 0, -1):
        t = prev - (i-1)*DAY
        total = 0.
        for s in sorted(target):
            a, b = data[s].get(t-DAY), data[s].get(t)
            if a is None or b is None or min(a[4], b[4]) <= 0:
                return 0.
            total += log(b[4]/a[4])/slots
        series.append(total)
    vol = stdev(series)*sqrt(365)
    return min(1., .15/vol) if vol > 0 else 0.


def replay(data, start, end, strategy, slots, fee=.001, slip=.001):
    risk_control = strategy == 'regime_risk'
    if risk_control:
        strategy = 'regime'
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
        if strategy == 'ema_adx':
            flags = {s:{'ema_adx':ema_adx_benchmark(data[s],prev)} for s in names[:slots]}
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
                    exit_now = (strategy in ('regime','ema_adx') and f[strategy] is False) or (strategy=='shock' and day-ages[s]>=5*DAY) or (strategy=='volume_breakout' and f['exit_breakout'] is True)
                    if exit_now:
                        target.discard(s)
                elif f[strategy] is True:
                    target.add(s)
        scale = risk_scale(data, target, prev, slots) if risk_control else 1.
        if risk_control:
            # Trim existing exposure at the next open; never increase existing sleeves.
            for s in sorted(held & target):
                if rows[s] is None:
                    continue
                units = ledger.positions[s][0]
                cap = 10000./slots*scale/rows[s][1]
                if units > cap + 1e-10:
                    ledger.execute(s, prev, rows[s], -min(units, units-cap))
                    if s not in ledger.positions:
                        ages.pop(s, None)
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
            budget = min(ledger.cash*.999999,10000./slots*scale)
            if budget <= 1e-8 or len(ledger.positions)>=slots:
                continue
            qty = budget/(rows[s][1]*(1+slip)*(1+fee))
            ledger.execute(s,prev,rows[s],qty)
            ages[s]=day
        value = ledger.equity(day,rows)
        equity.append(value)
        peak=max(peak,value)
        dd=max(dd,1-value/peak)
    # Replay inventory with the same arithmetic and reset semantics as Ledger.
    # This avoids carrying floating-point dust across completed episodes.
    inventory, episode_pnl, completed = {}, {}, []
    for t in ledger.trades:
        s = t['symbol']
        remaining = inventory.get(s, 0.) + t['quantity']
        if t['realized_pnl'] is not None:
            episode_pnl[s] = episode_pnl.get(s, 0.) + t['realized_pnl']
        if remaining == 0.:
            inventory.pop(s, None)
            completed.append(episode_pnl.pop(s, 0.))
        else:
            inventory[s] = remaining
    if inventory != {s: p[0] for s, p in ledger.positions.items()}:
        raise ValueError('episode inventory differs from execution ledger')
    pnls=[t['realized_pnl'] for t in ledger.trades if t['realized_pnl'] is not None]
    episode_loss = -sum(p for p in completed if p < 0)
    episode_gains = sum(p for p in completed if p > 0)
    loss=-sum(p for p in pnls if p<0)
    gains=sum(p for p in pnls if p>0)
    windows=[equity[i]/equity[i-90]-1 for i in range(90,len(equity),90)]
    return dict(net_return=equity[-1]/equity[0]-1,max_drawdown=dd,
                profit_factor=gains/loss if loss else None,closed_trades=len(pnls),
                natural_closed_trades=len(completed),
                natural_profit_factor=episode_gains/episode_loss if episode_loss else None,
                fills=len(ledger.trades),costs=ledger.costs,rejected=rejected,
                median_90d=median(windows) if windows else None,windows_90d=windows,
                open_positions=len(ledger.positions))

def run(folder,phase):
    check_ema_adx_benchmark()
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
    return dict(phase=phase,results=results,limitations=['Retrospective cohort; no verified listing dates','Initial fixed sleeves; one exploratory covariance-scaled regime variant; fixed EMA20/50 + ADX14 >=25 benchmarks added after selection was observed; descriptive only','PF realized exits only; open inventory marked at close','Original grid frozen; risk variant added after selection was observed, so selection is exploratory for it'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--phase',choices=['development','selection'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a.data,a.phase),indent=2,allow_nan=False))
