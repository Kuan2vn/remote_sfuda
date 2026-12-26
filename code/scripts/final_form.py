"""The form of PIC-ST that the paper reports (docs/EXPERIMENTS_V3.md, section 7), and what is taken away from it to see
which part carries the gain.

One rule for every benchmark: GSD and season restored, the weight of the restored look falling from 1/2 to 0, and bands
changed only if exactly one of the two sensors has a near-infrared band. If the target lacks it, it is rebuilt and the other
planes stay (`decay_nir`). If the source lacks it, it is dropped and the source's planes are read from the visible bands
(`decay`). On love2pd no band changes and the two arms are the same.

The arms below are declared here and not in restoration.py: every PIC-ST run stores the hash of that file and refuses to
resume after a change to it, so runs that were cut off could not be finished.
"""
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
