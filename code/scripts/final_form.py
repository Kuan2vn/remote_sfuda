"""The form of PIC-ST that the paper reports (docs/EXPERIMENTS_V3.md, section 7), and what is taken away from it to see
which part carries the gain.

One rule for every benchmark: GSD and season restored, the weight of the restored look falling from 1/2 to 0, and bands
changed only if exactly one of the two sensors has a near-infrared band. If the target lacks it, it is rebuilt and the other
planes stay (`decay_nir`). If the source lacks it, it is dropped and the source's planes are read from the visible bands
(`decay`). On love2pd no band changes and the two arms are the same.

The arms below are declared here and not in restoration.py: every PIC-ST run stores the hash of that file and refuses to
resume after a change to it, so runs that were cut off could not be finished.
"""
import json

from scripts import restoration
from scripts.restoration import ARMS

METHOD = {'vh2pd_rgb': 'decay_nir', 'vh2pd_irrg': 'decay_nir', 'pd2vh_irrg': 'decay_nir',
          'pdrgb2vh': 'decay', 'love2vh': 'decay', 'love2pd': 'decay'}
CONFIRM = ('pdrgb2vh', 'love2vh')                 # no decision about the method has read their scores
ISPRS = ('vh2pd_irrg', 'pd2vh_irrg', 'vh2pd_rgb')  # hosts, seeds, ablations and other methods are compared on these
ARMS.update(
    decay_nir_no_gsd=dict(bands=True, season=True, nir_only=True, fade=True),
    decay_nir_no_season=dict(gsd=True, bands=True, nir_only=True, fade=True),
    decay_nir_no_bands=dict(gsd=True, season=True, fade=True))
# part of the method -> {benchmark: the arm that is the method without it}, with DT-ST
PARTS = {
    'season': {b: 'decay_nir_no_season' for b in ISPRS},
    'gsd': {b: 'decay_nir_no_gsd' for b in ISPRS},
    'bands': {'vh2pd_rgb': 'decay_nir_no_bands', 'pdrgb2vh': 'decay_nir', 'love2vh': 'decay_nir'},
    # the same looks with the fixed weight 1/2; both arms are older and have these names
    'falling weight': {'vh2pd_irrg': 'gsd_season', 'pd2vh_irrg': 'gsd_season', 'vh2pd_rgb': 'visible_kept'},
    # generic views share the falling weight instead of the restored look
    'acquisition': {b: 'decay_tta' for b in ISPRS}}

# The fourth pair of Potsdam and Vaihingen, compared like the other three since 2026-12-31. Its parts stand apart from PARTS:
# rule F3 was read without them, and it stays as it was.
FOURTH = 'pdrgb2vh'
ARMS['decay_no_gsd'] = dict(bands=True, season=True, fade=True)
FOURTH_PARTS = {'season': 'decay_gsd_bands', 'gsd': 'decay_no_gsd', 'falling weight': 'picst', 'acquisition': 'decay_tta'}

LARGE_GAP = ('love2pd', 'love2vh')  # GSD factor above 2: here the weight may fall from 1 instead of 1/2 (rule F5)
WEIGHT_FROM_1 = 'decay_from_1'
WEIGHT_FROM_1_NO_GSD = 'decay_from_1_no_gsd'
ARMS[WEIGHT_FROM_1_NO_GSD] = dict(bands=True, season=True, fade=True, start=1.0)
# Is it the right GSD factor, or only a rescaled image? The method with the inverse factor: it enlarges where the method
# shrinks, and the other way round; bands and season stay right. ('reversed' of restoration.py turns the season too.)
INVERSE_GSD = 'decay_nir_inverse_gsd'


# The images for the paper (export_figures.py): benchmark -> the host and the arm that they show
SHOWN = {b: ('dtst', WEIGHT_FROM_1) if b in LARGE_GAP else ('s3t', arm) for b, arm in METHOD.items()}


def shown_runs(name, runs, seed):
    """{'host' | 'picst': run folder} of the two runs that the images of a benchmark compare."""
    host, arm = SHOWN[name]
    return {key: runs / name / host / a / f'seed{seed}' for key, a in (('host', 'host'), ('picst', arm))}


def best_seed(folders):
    """Of all finished runs, earlier ones included: the seed whose saved model is best on the dev tiles. `folders` gives the
    run folders of a seed; all of them must have their model, and the last one is scored. None while there is none."""
    scores = {}
    for seed in (1, 2, 3):
        runs = folders(seed)
        if all((f / 'RESULT.json').exists() and (f / 'warm' / 'last.pth').exists() for f in runs):
            scores[seed] = json.loads((runs[-1] / 'RESULT.json').read_text(encoding='utf-8'))['endpoint']['dev_score']
    return max(scores, key=scores.get) if scores else None


def shown_seed(name, runs):
    return best_seed(lambda seed: list(shown_runs(name, runs, seed).values()))


def shown_models(name, runs):
    """{label: '<host>/<arm>/seed<k>'} of every model that the images can show now: the pair of shown_runs first, then the other
    methods of the main table. Empty while the pair is missing."""
    seed, (shown, arm) = shown_seed(name, runs), SHOWN[name]
    if seed is None:
        return {}
    out = {'host': f'{shown}/host/seed{seed}', 'picst': f'{shown}/{arm}/seed{seed}'}
    for host, a in (('prosfda', 'host'), *((h, a) for h in ('stable_st', 'dtst', 's3t') if h != shown for a in ('host', arm))):
        k = best_seed(lambda seed: [runs / name / host / a / f'seed{seed}'])
        if k:
            out[host if a == 'host' else f'{host}_picst'] = f'{host}/{a}/seed{k}'
    return out


def resolve(meta, arm, table=None):
    """restoration.resolve, plus the arm that cannot be written as an entry of ARMS."""
    if arm != INVERSE_GSD:
        return restoration.resolve(meta, arm, table)
    full = restoration.resolve(meta, 'decay_nir', table)
    if full is None or full['looks'][1]['scale'] == 1:
        return None
    recorded, look = full['looks']
    return restoration.validate(dict(full, arm=arm, looks=[recorded, dict(look, scale=1 / look['scale'])]))
