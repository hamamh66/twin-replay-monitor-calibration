"""Block-level analysis of the calibration-domain comparison.

Reads Code/block_outcomes.npz (missed events and normal alarm onsets for every block, reconstruction,
scenario and monitor, written by the notebook) and Code/results.json, and writes
Code/paired_calibration.json.  Needs NumPy only.  Run from the project root:
    python Code/paired_analysis.py
"""
import json
from pathlib import Path
import numpy as np


def feasible(alarms, D, b):
    return np.asarray(alarms) <= b * D + 1e-9


def pick(loss, alarms, feas):
    """Lowest loss among feasible monitors; ties by lower alarm count, then identifier."""
    idx = [i for i in range(len(loss)) if feas[i]]
    return min(idx, key=lambda i: (loss[i], alarms[i], i)) if idx else None


def audit(miss, alarms, n, cap):
    """Common-feasible minimax-regret rule.  miss, alarms: [scenario, monitor] counts.
    Returns (j, B, reason); j is None on abstention, B the worst excess missed fraction."""
    m, a = np.asarray(miss, float), np.asarray(alarms, float)
    assert m.shape == a.shape and m.ndim == 2 and n > 0
    feas = a <= cap + 1e-9
    if not feas.any(axis=1).all():
        return None, None, 'scenario without feasible monitor'
    oracle = np.where(feas, m, np.inf).min(axis=1)
    worst = np.where(feas, m - oracle[:, None], np.inf).max(axis=0) / n
    if not np.isfinite(worst).any():
        return None, worst, 'incompatible feasible sets'
    j = min(range(len(worst)), key=lambda i: (worst[i], a[:, i].max(), i))
    return j, worst, 'ok'


def qmr(miss, alarms, n, cap, q=1.0):
    """Quantile-feasible minimax regret.  A monitor is admissible when it meets the alarm budget
    in at least a share q of the scenarios; its worst regret is taken over the scenarios in which
    it is feasible.  q = 1 recovers audit().  Returns (j, B, share, reason)."""
    m, a = np.asarray(miss, float), np.asarray(alarms, float)
    feas = a <= cap + 1e-9
    share = feas.mean(axis=0)
    ok = feas.any(axis=1)                               # scenarios that admit a comparator
    if not ok.any():
        return None, None, share, 'no feasible monitor in any scenario'
    if q >= 1 - 1e-9 and not ok.all():
        return None, None, share, 'scenario without feasible monitor'
    oracle = np.where(feas, m, np.inf).min(axis=1)
    d = np.where(feas, m - oracle[:, None], -np.inf)
    worst = d.max(axis=0) / n
    adm = (share >= q - 1e-9) & np.isfinite(worst)
    if not adm.any():
        return None, worst, share, 'no admissible monitor'
    j = min(np.flatnonzero(adm), key=lambda i: (worst[i], -share[i], a[:, i].max(), i))
    return int(j), worst, share, 'ok'


def reference_outcome(j, ref, N, D, b):
    """(status, regret, excess alarm rate).  status: 'abstain', 'no comparator', 'violation', 'feasible'."""
    if j is None:
        return 'abstain', np.nan, np.nan
    fr = feasible(ref[:, 1], D, b)
    if not fr.any():
        return 'no comparator', np.nan, np.nan
    if not fr[j]:
        return 'violation', np.nan, ref[j, 1] / D - b
    return 'feasible', (ref[j, 0] - ref[fr, 0].min()) / N, 0.0


def decide(block, m, b, key='twin'):
    """All twin-side decisions for one block and reconstruction method m (no reference outcomes)."""
    tw, N, D = block[key][m], block['N'], block['D']
    miss, al = tw[..., 0], tw[..., 1]
    feas = feasible(al, D, b)
    winners = [pick(miss[v], al[v], feas[v]) for v in range(len(miss))]
    nom = winners[0]
    share = float(np.mean([w == nom for w in winners])) if nom is not None else 0.0
    votes = [w for w in winners if w is not None]
    vote = max(sorted(set(votes)), key=votes.count) if votes else None
    vshare = votes.count(vote) / len(winners) if votes else 0.0
    j, B, why = audit(miss, al, N, b * D)
    out = dict(nom=nom, share=share, vote=vote, vshare=vshare, mmr=j,
               B=float(B[j]) if j is not None else np.nan, why=why,
               G=int(feas.all(0).sum()), F0=int(feas[0].sum()), q={})
    for k in range(1, len(miss) + 1):                   # the whole quantile-feasible family
        jq, Bq, sh, _ = qmr(miss, al, N, b * D, k / len(miss))
        out['q'][k] = (jq, float(Bq[jq]) if jq is not None else np.nan)
    return out


METHODS = ['OL', 'SYNC', 'ACT', 'ACT+RES']
NAMES = ['SEAS', 'PCA', 'T2', 'IFOR', 'ARX', 'CUSUM']
SCEN = ['nominal', 'demand -8%', 'demand +8%', 'phase +1 h', 'phase -1 h', 'roughness -15%', 'roughness +15%']
KEY = {'frozen': 'twin', 'matched': 'twin_matched'}


def block_cost(j, r, b, lam, a):
    st, reg, exc = reference_outcome(j, r['ref'], r['N'], r['D'], b)
    return {'feasible': reg, 'violation': lam, 'abstain': a}[st], st, exc


def boot_ci(x, rng, n=4000):
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def paired_analysis(R, q_star, b=0.5, seed=11):
    rng = np.random.default_rng(seed)
    n = len(R); third = n // 3
    tune, test = R[:third], R[2 * third:]
    out = {'n_blocks': n, 'n_test': len(test), 'budget': b}
    ref = np.array([r['ref'] for r in R]); D = np.array([r['D'] for r in R]); N = np.array([r['N'] for r in R])
    fr = feasible(ref[..., 1], D[:, None], b)

    # A. eligibility transitions over monitor-block pairs, nominal scenario
    out['transitions'] = {}
    for m, name in enumerate(METHODS):
        f = {d: feasible(np.array([r[k][m, 0, :, 1] for r in R]), D[:, None], b) for d, k in KEY.items()}
        wf, wm = f['frozen'] != fr, f['matched'] != fr
        out['transitions'][name] = dict(
            pairs=int(fr.size), wrong_frozen=int(wf.sum()), wrong_matched=int(wm.sum()),
            wrong_both=int((wf & wm).sum()), corrected=int((wf & ~wm).sum()), introduced=int((~wf & wm).sum()),
            false_exclusion={d: int((fr & ~f[d]).sum()) for d in f},
            false_admission={d: int((~fr & f[d]).sum()) for d in f},
            reference_feasible=int(fr.sum()),
            by_monitor={NAMES[i]: dict(false_exclusion={d: int((fr & ~f[d])[:, i].sum()) for d in f},
                                       false_admission={d: int((~fr & f[d])[:, i].sum()) for d in f})
                        for i in range(6)})

    # B-D. block-level decisions on the test split
    out['decisions'] = {}
    costs = {}
    for m, name in enumerate(METHODS):
        res = {}
        for d, k in KEY.items():
            ch = [decide(r, m, b, k)['nom'] for r in test]
            det = [block_cost(j, r, b, 1.0, 1.0) for j, r in zip(ch, test)]
            status = np.array([x[1] for x in det])
            excess = [x[2] for x in det if x[1] == 'violation']
            # is some reference optimum excluded by the replay budget test?
            excl = 0
            for r in test:
                frr = feasible(r['ref'][:, 1], r['D'], b)
                best = [i for i in range(6) if frr[i] and r['ref'][i, 0] == r['ref'][frr, 0].min()]
                ft = feasible(r[k][m, 0, :, 1], r['D'], b)
                excl += int(not any(ft[i] for i in best))
            over = sorted(int(r['ref'][j, 1] - np.floor(b * r['D'] + 1e-9)) for j, r, x in zip(ch, test, det)
                          if x[1] == 'violation')
            res[d] = dict(feasible=int((status == 'feasible').sum()), violations=int((status == 'violation').sum()),
                          violation_onsets_over_cap=over,
                          abstentions=int((status == 'abstain').sum()),
                          excess_events=int(round(sum(x[0] * r['N'] for x, r in zip(det, test) if x[1] == 'feasible'))),
                          reference_optimum_excluded=excl,
                          violation_excess_rate=dict(values=[round(float(e), 3) for e in sorted(excess)],
                                                     median=float(np.median(excess)) if excess else None,
                                                     max=float(max(excess)) if excess else None))
            costs[(name, d)] = (ch, status)
        # paired cost difference frozen - matched per block
        pc = {}
        for lam in (1.0, 2.0, 3.0):
            cf = np.array([block_cost(j, r, b, lam, 1.0)[0] for j, r in zip(costs[(name, 'frozen')][0], test)])
            cm = np.array([block_cost(j, r, b, lam, 1.0)[0] for j, r in zip(costs[(name, 'matched')][0], test)])
            dd = cf - cm
            pc[str(lam)] = dict(frozen=float(cf.mean()), matched=float(cm.mean()), saving=float(dd.mean()),
                                ci=boot_ci(dd, rng), matched_better=int((dd > 1e-12).sum()),
                                frozen_better=int((dd < -1e-12).sum()), tied=int((np.abs(dd) <= 1e-12).sum()))
        # bootstrap of the break-even penalty (abstention cost 1)
        sf, sm = costs[(name, 'frozen')][1], costs[(name, 'matched')][1]
        regf = np.array([block_cost(j, r, b, 0, 0)[0] for j, r in zip(costs[(name, 'frozen')][0], test)])
        regm = np.array([block_cost(j, r, b, 0, 0)[0] for j, r in zip(costs[(name, 'matched')][0], test)])
        vf, vm = (sf == 'violation').astype(float), (sm == 'violation').astype(float)
        af, am = (sf == 'abstain').astype(float), (sm == 'abstain').astype(float)
        idx = rng.integers(0, len(test), (4000, len(test)))
        num = (regf - regm - (am - af))[idx].sum(1); den = (vm - vf)[idx].sum(1)
        ok = den > 0
        lam_star = num[ok] / den[ok]
        res['paired_cost'] = pc
        res['break_even'] = dict(point=float((regf - regm - (am - af)).sum() / (vm - vf).sum()),
                                 ci=[float(np.percentile(lam_star, 2.5)), float(np.percentile(lam_star, 97.5))],
                                 resamples_without_extra_violations=int((~ok).sum()))
        out['decisions'][name] = res

    # E. paired contrasts between reconstructions (matched thresholds, unit costs)
    unit = {name: np.array([block_cost(j, r, b, 1.0, 1.0)[0] for j, r in zip(costs[(name, 'matched')][0], test)])
            for name in METHODS}
    out['reconstruction_contrasts'] = {
        f'{x} - ACT': dict(mean=float((unit[x] - unit['ACT']).mean()), ci=boot_ci(unit[x] - unit['ACT'], rng))
        for x in ('OL', 'SYNC', 'ACT+RES')}

    # F. transfer condition with error bounds taken from the tuning split (ACT)
    m = 2
    out['transfer'] = {}
    for d, k in KEY.items():
        eL = np.array([np.abs(r[k][m, 0, :, 0] - r['ref'][:, 0]) / r['N'] for r in tune])
        eU = np.array([np.abs(r[k][m, 0, :, 1] - r['ref'][:, 1]) / r['D'] for r in tune])
        row = {}
        for lab, qq in (('max', 1.0), ('q90', 0.9)):
            e, h = np.quantile(eL, qq, axis=0), np.quantile(eU, qq, axis=0)
            fired = correct = 0
            for r in test:
                Lv, uv = r[k][m, 0, :, 0] / r['N'], r[k][m, 0, :, 1] / r['D']
                j = pick(r[k][m, 0, :, 0], r[k][m, 0, :, 1], feasible(r[k][m, 0, :, 1], r['D'], b))
                if j is None or uv[j] + h[j] > b:
                    continue
                P = [i for i in range(6) if i != j and uv[i] - h[i] <= b]
                if all(Lv[i] - Lv[j] > e[i] + e[j] for i in P):
                    fired += 1
                    st, reg, _ = reference_outcome(j, r['ref'], r['N'], r['D'], b)
                    correct += int(st == 'feasible' and reg == 0)
            row[lab] = dict(loss_bound_events={NAMES[i]: round(float(6 * e[i]), 2) for i in range(6)},
                            alarm_rate_bound={NAMES[i]: round(float(h[i]), 3) for i in range(6)},
                            condition_met=fired, winner_optimal_when_met=correct)
        out['transfer'][d] = row

    # G. displaced nominal scenario: each non-nominal scenario in turn plays the nominal role
    out['displaced_nominal'] = {}
    for d, k in KEY.items():
        dec = [decide(r, 2, b, k) for r in test]
        cq = np.array([block_cost(x['q'][q_star[d]][0], r, b, 1.0, 1.0)[0] for x, r in zip(dec, test)])
        rows = {}
        for v in range(7):
            ch = [pick(r[k][2, v, :, 0], r[k][2, v, :, 1], feasible(r[k][2, v, :, 1], r['D'], b)) for r in test]
            det = [block_cost(j, r, b, 1.0, 1.0) for j, r in zip(ch, test)]
            cn = np.array([x[0] for x in det]); st = np.array([x[1] for x in det])
            rows[SCEN[v]] = dict(violations=int((st == 'violation').sum()), abstentions=int((st == 'abstain').sum()),
                                 regret=float(np.mean([x[0] for x in det if x[1] == 'feasible'])),
                                 cost=float(cn.mean()), qmr_minus_nominal=float((cq - cn).mean()),
                                 ci=boot_ci(cq - cn, rng))
        out['displaced_nominal'][d] = dict(q_star=q_star[d], qmr_cost=float(cq.mean()), scenarios=rows)
    return out


if __name__ == '__main__':
    code = Path(__file__).resolve().parent
    z = np.load(code / 'block_outcomes.npz')
    summary = json.loads((code / 'results.json').read_text())
    R = [dict(N=int(z['N'][i]), D=float(z['D'][i]), ref=z['ref'][i], twin=z['twin'][i],
              twin_matched=z['twin_matched'][i]) for i in range(len(z['N']))]
    q_star = {d: summary['q_star'][d + '|ACT'] for d in KEY}
    res = paired_analysis(R, q_star)
    # consistency with the stored summary
    for name in METHODS:
        for d in KEY:
            s, t = summary['decisions'][d + '|' + name]['nom'], res['decisions'][name][d]
            assert t['violations'] == round(s['violation'] * s['n']) and t['abstentions'] == round((1 - s['recommended']) * s['n'])
        t = res['transitions'][name]
        assert abs(1 - t['wrong_matched'] / t['pairs'] - summary['fidelity']['matched|' + name]['feasibility_agreement']) < 1e-9
    (code / 'paired_calibration.json').write_text(json.dumps(res, indent=1))
    for name in METHODS:
        t, d = res['transitions'][name], res['decisions'][name]
        print(f"{name:8s} errors frozen {t['wrong_frozen']} matched {t['wrong_matched']} both {t['wrong_both']} | "
              f"false exclusions {t['false_exclusion']['frozen']}->{t['false_exclusion']['matched']} | "
              f"false admissions {t['false_admission']['frozen']}->{t['false_admission']['matched']} | "
              f"reference optimum excluded {d['frozen']['reference_optimum_excluded']}->{d['matched']['reference_optimum_excluded']} | "
              f"saving at unit cost {d['paired_cost']['1.0']['saving']:.3f} "
              f"[{d['paired_cost']['1.0']['ci'][0]:.3f}, {d['paired_cost']['1.0']['ci'][1]:.3f}] | "
              f"break-even {d['break_even']['point']:.2f} [{d['break_even']['ci'][0]:.2f}, {d['break_even']['ci'][1]:.2f}]")
    print('Reconstruction contrasts (unit cost, matched):', {k: (round(v['mean'], 3), [round(x, 3) for x in v['ci']])
                                                              for k, v in res['reconstruction_contrasts'].items()})
    for d in KEY:
        print('Transfer condition,', d, {k: (v['condition_met'], v['winner_optimal_when_met']) for k, v in res['transfer'][d].items()})
        print('Displaced nominal,', d, {k: (round(v['qmr_minus_nominal'], 3), [round(x, 3) for x in v['ci']])
                                        for k, v in res['displaced_nominal'][d]['scenarios'].items()})
