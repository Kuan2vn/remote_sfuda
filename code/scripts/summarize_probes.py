"""Collect the probe outputs (<probes>/*/probe.json, <probes>/*/residual.json) into <probes>/PROBES.md, applying the
decision rules declared in docs/PROBES_GENERALIZATION.md (fixed on 2026-12-21, before any probe was run).

  python code/scripts/summarize_probes.py --probes probes_v2
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def fmt(value, digits=3):
    if value is None:
        return 'n/a'
    if isinstance(value, bool):
        return 'yes' if value else 'no'
    if isinstance(value, (int, float)):
        return f'{value:.{digits}f}'
    return str(value)


def flag(rule):
    return 'n/a' if rule is None else ('pass' if rule['passes'] else 'no')


def proposal1_verdict(r):
    """Decision for proposal 1 from ea_pd2vh_irrg (the new direction)."""
    if r is None:
        return 'not run (needs runs_v2/pd2vh_irrg/source/last.pth)'
    rules = r['rules']
    if not rules['A1_gap']['passes']:
        return ('NO GAP: the PD source model does not mis-estimate tree on VH, so the signed estimate adds nothing '
                'there; PD->VH stays a no-harm check and generality must come from a second seasonal dataset (E-C).')
    if not (rules['A2_estimate']['passes'] and rules['A3_specific']['passes']):
        return ('RETHINK: there is a tree gap but the leaf-off edit does not restore it (A2) or a random edit does '
                'as well (A3).')
    return ('GO: implement the signed floor in training and run E-T1 on pd2vh_irrg (3 hosts x 3 seeds, 9k endpoint). '
            f"Test-time gain of the offset (reported, not a criterion): {rules['A4_gain']['value']:+.2f} mIoU.")


def gsd_verdict(native, gsd):
    ratio_n = native['scores']['target_eval']['zero']['pred_over_gt'][native['vegetation_class']]
    ratio_g = gsd['scores']['target_eval']['zero']['pred_over_gt'][gsd['vegetation_class']]
    if not ratio_n or not ratio_g:
        return ratio_n, ratio_g, None, 'n/a'
    if 0.8 <= ratio_n <= 1.25:
        return ratio_n, ratio_g, None, 'no vegetation gap at the native GSD (nothing to explain)'
    share = 1 - abs(math.log(ratio_g)) / abs(math.log(ratio_n))
    verdict = ('GSD explains most of the gap: the phenology story must be reframed' if share >= 0.5 else
               'the gap is not GSD: the phenology story stands' if share <= 0.2 else 'both contribute')
    return ratio_n, ratio_g, share, verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--probes', type=Path, required=True)
    a = ap.parse_args()
    runs = {p.parent.name: json.loads(p.read_text()) for p in sorted(a.probes.glob('*/probe.json'))}
    residual = {p.parent.name: json.loads(p.read_text()) for p in sorted(a.probes.glob('*/residual.json'))}
    lines = ['# Probes for the PIC-ST generalisation study', '',
             'Rules as declared in docs/PROBES_GENERALIZATION.md on 2026-12-21. Labels were used only for scoring.', '']

    lines += ['## E-A: leaf-off estimate in both directions (source models, 512 px chips)', '',
              '| run | s | D | D_rand | Delta | pi* | pi_rand | GT | closure pi* | closure random | veg pred/GT (test) '
              '| mIoU zero | restore | random | oracle (b) | A1 | A2 | A3 | A4 | S1 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|']
    for name, r in runs.items():
        if not name.startswith('ea_'):
            continue
        tr, ev, sc, ru = r['estimate_target_train'], r['estimate_target_eval_sample'], r['scores']['target_eval'], r['rules']
        veg = r['vegetation_class']
        rule = flag if r['sign'] else (lambda _: 'n/a')  # s = 0: the method abstains, the rules do not apply
        lines.append(f"| {name} | {r['sign']} | {fmt(tr['D'])} | {fmt(tr['D_rand'])} | {fmt(tr['Delta'])} | "
                     f"{fmt(ev['pi_star'])} | {fmt(ev['pi_rand'])} | {fmt(ev.get('gt'))} | {fmt(ev.get('closure_star'))} | "
                     f"{fmt(ev.get('closure_rand'))} | {fmt(sc['zero']['pred_over_gt'][veg])} | {sc['zero']['miou']:.2f} | "
                     f"{sc['restore']['miou']:.2f} | {sc['random']['miou']:.2f} | {sc['oracle']['miou']:.2f} "
                     f"({sc['oracle']['offset']:+.2f}) | {flag(ru['A1_gap'])} | {rule(ru['A2_estimate'])} | "
                     f"{rule(ru['A3_specific'])} | {rule(ru['A4_gain'])} | {flag(ru.get('S1_reproduces_gate'))} |")
    lines += ['', f"**Proposal 1 (PD->VH IRRG):** {proposal1_verdict(runs.get('ea_pd2vh_irrg'))}"]
    spec = [runs.get(n) for n in ('ea_vh2pd_irrg', 'ea_vh2pd_rgb')]
    if all(spec):
        a3 = [s['rules']['A3_specific']['passes'] for s in spec]
        lines.append('**Is the VH->PD estimate specific to leaf-off?** ' + (
            'yes on IRRG and RGB' if all(a3) else 'NO on IRRG and RGB: a random edit of the same size does as well; '
            'the phenology claim of v3 is at risk' if not any(a3) else 'mixed (IRRG ' + fmt(a3[0]) + ', RGB ' + fmt(a3[1]) + ')'))
    sanity = [n for n, r in runs.items() if r['rules'].get('S1_reproduces_gate') and not r['rules']['S1_reproduces_gate']['passes']]
    if sanity:
        lines.append(f"**Sanity S1 failed for {', '.join(sanity)}: the probe does not reproduce gate.json; check before "
                     'using any number above.**')

    lines += ['', '## E-B: ground sample distance (whole tiles, source models)', '',
              '| benchmark | scale | veg pred/GT native | veg pred/GT at source GSD | GSD share of the gap | verdict | '
              'restore gain at source GSD (B2, reported) |', '|---|---:|---:|---:|---:|---|---:|']
    for name, native in runs.items():
        if not (name.startswith('eb_') and name.endswith('_native')):
            continue
        gsd = runs.get(name[:-len('_native')] + '_gsd')
        if gsd is None:
            continue
        rn, rg, share, verdict = gsd_verdict(native, gsd)
        sc = gsd['scores']['target_eval']
        gain = sc['restore']['miou'] - sc['zero']['miou']
        lines.append(f"| {name[3:-7]} | {gsd['scale']:g} | {fmt(rn)} | {fmt(rg)} | {fmt(share)} | {verdict} | "
                     f"{gain:+.2f} |")

    lines += ['', '## E-D: residual-class decomposition (LoveDA)', '']
    for name, r in residual.items():
        lines += [f"{name}: base mIoU {r['base_miou']:.2f}; absorber {r['absorber']} pred/GT "
                  f"{fmt(r['base_pred_over_gt'][r['absorber']])}", '',
                  '| clustering | gain after cross-fitted oracle relabelling |', '|---|---:|']
        lines += [f"| {m} | {v['gain']:+.2f} |" for m, v in r['relabelled'].items()]
        lines += ['', f"AUROC on confident absorber cells (p >= {r['confident']:g}; rule D2, positive share "
                  f"{fmt(r['auroc_positive_share']['confident'])}): "
                  + ', '.join(f'{k} {fmt(v)}' for k, v in r['auroc']['confident'].items()),
                  f"AUROC on all absorber cells (reported, positive share {fmt(r['auroc_positive_share']['all'])}): "
                  + ', '.join(f'{k} {fmt(v)}' for k, v in r['auroc']['all'].items()), '']
        d1, d2 = r['rules']['D1_separable']['passes'], r['rules']['D2_label_free']['passes']
        lines.append('**Proposal 2:** ' + ('GO: features separate the absorbed pixels beyond the RGB null and a '
                                         'label-free score sees them; write its method spec.' if d1 and d2 else
                                         'PARK: separable, but no label-free score finds the absorbed pixels.' if d1 else
                                         'STOP: the source features do not separate the absorbed pixels beyond the null.'))
    (a.probes / 'PROBES.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
