"""PIC-ST: the teacher labels every target image from two looks at the same ground, the image as it was recorded and the
image as the source acquisition would have recorded it. The student only ever sees the recorded image, and the final
model reads the recorded image once.

    teacher probability = mean over the looks of softmax(z(look(x)) + season(look) * d * e_vegetation)

The restored look follows from the acquisition metadata (configs/acquisition.json); nothing is tuned or selected:
  GSD     the image is resampled to the ground sampling distance of the source (factor GSD_target / GSD_source);
  bands   every source band is read from the target band closest in wavelength; a near-infrared band that the target
          lacks is rebuilt as R + max(2G - R - B, 0): vegetation is bright in the NIR and the green excess marks it;
  season  leaves cannot be drawn into an image, so this operator acts on the vegetation logit of the restored look:
          +d if the source was flown leaf-on and the target leaf-off, -d in the opposite case, nothing otherwise.
          d is the median drop of the model's own vegetation margin under the leaf-off edit of dtst_phenology.py:
          no labels; re-estimated every 50 updates, pooled over the last 20 batches. It is measured on the recorded
          image, so that the season operator is the same in every arm.
Where the two acquisitions agree in all three, there is no restored look and the method is its host.

resolve(metadata, arm) turns a benchmark and an arm (ARMS: the method, its ablations, its controls) into explicit
settings; the trainer reads only those (train_SND_remote.py --restore-config).
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.dtst_phenology import _margin, _normalised, _pixels, leaf_off

ACQUISITION = Path(__file__).resolve().parents[1] / 'configs' / 'acquisition.json'
VEGETATION = {6: (3, [0, 2, 5]), 7: (5, [0, 4, 6])}  # classes -> (vegetation class, its ground classes), as picst_gate.py
ESTIMATOR = dict(texture=0.5, update_every=50, buffer=20, warm_start_batches=20)
FADE = 9000  # updates of a run (run_v3.ENDPOINT): the arms 'decay*' bring the weight of the restored look to 0 at its end
MAX_SCALE = 2.6  # larger enlargements cannot be read during training
_ALL = dict(gsd=True, bands=True, season=True)
ARMS = {
    'picst':         _ALL,
    # which operator carries the gain: with the host and picst these six complete a 2 x 2 x 2 design
    'gsd':           dict(gsd=True),
    'bands':         dict(bands=True),
    'season':        dict(season=True),
    'gsd_bands':     dict(gsd=True, bands=True),
    'gsd_season':    dict(gsd=True, season=True),
    'bands_season':  dict(bands=True, season=True),
    # how the restored look is used
    'restored_only': dict(_ALL, use='only'),          # the teacher never reads the recorded image
    'aligned':       dict(gsd=True, bands=True, use='input'),  # the usual input alignment: student and test read it too
    'source_reader': dict(_ALL, reader='source'),     # the frozen source model reads the restored look
    'decay':         dict(_ALL, fade=True),           # the teacher reads it with a weight that falls linearly from 1/2 to 0
    'decay_nir':       dict(_ALL, nir_only=True, fade=True),   # ... and only a missing NIR plane is rebuilt, the others stay
    'decay_from_1':    dict(_ALL, fade=True, start=1.0),       # ... and the weight falls from 1 instead of 1/2
    'decay_gsd_bands': dict(gsd=True, bands=True, fade=True),  # decay without season
    'decay_tta':       dict(generic=True, fade=True),          # the generic looks of tta share the falling weight
    'season_both':   dict(_ALL, season_both=True),    # the season shift on both looks
    'season_native': dict(season=True, use='only'),   # the season shift alone, at full strength (the earlier PIC-ST C0)
    'visible_kept':  dict(_ALL, visible_kept=True),   # only the NIR plane is rebuilt, the visible planes stay as recorded
    # is it knowledge of the acquisition?
    'tta':           dict(generic=True),              # as many or more looks, but generic: recorded, flipped, x0.75, x1.25
    'reversed':      dict(_ALL, reversed=True),       # the metadata read backwards: inverse GSD factor, opposite season
}


def domains(meta):
    """((domain, bands) of the source, (domain, bands) of the target) of a benchmark's metadata.json."""
    if meta['dataset'] == 'loveda':
        return ('loveda', 'RGB'), ('loveda', 'RGB')
    return (meta['source'], meta['source_bands']), (meta['target'], meta['target_bands'])


def plan(meta, table=None):
    """What differs between the two acquisitions: GSD factor, source planes in target bands, sign of the season shift."""
    table = table or json.loads(ACQUISITION.read_text(encoding='utf-8'))
    (s_name, s_bands), (t_name, t_bands) = domains(meta)
    source, target = table['domains'][s_name], table['domains'][t_name]
    wanted, have = source['bands'][s_bands], target['bands'][t_bands]
    nm = table['wavelength_nm']

    def nearest(band):
        if band in have:
            return band
        if band == 'NIR':
            return 'NIR*'
        return min((b for b in have if b != 'NIR'), key=lambda b: abs(nm[b] - nm[band]))

    return dict(scale=target['gsd_cm'] / source['gsd_cm'], bands=list(have), planes=[nearest(b) for b in wanted],
                season={('on', 'off'): 1, ('off', 'on'): -1}.get((source['leaves'], target['leaves']), 0))


def _settings(meta, arm, table):
    spec, p = ARMS[arm], plan(meta, table)
    recorded = dict(scale=1.0, planes=p['bands'], flip=False, season=0)
    align = None
    if spec.get('generic'):
        looks = [recorded, dict(recorded, flip=True), dict(recorded, scale=0.75), dict(recorded, scale=1.25)]
    else:
        scale, planes, season = p['scale'], p['planes'], p['season']
        if spec.get('reversed'):
            scale, planes, season = 1 / scale, p['bands'], -season
        if spec.get('visible_kept') or spec.get('nir_only'):
            if 'NIR*' not in planes and not spec.get('nir_only'):
                return None
            planes = [q if q == 'NIR*' else p['bands'][i] for i, q in enumerate(planes)]
        look = dict(scale=scale if spec.get('gsd') else 1.0, planes=planes if spec.get('bands') else p['bands'],
                    flip=False, season=season if spec.get('season') else 0)
        if look == recorded or look['scale'] > MAX_SCALE:
            return None
        looks = [look] if spec.get('use') else [dict(recorded, season=season if spec.get('season_both') else 0), look]
        if spec.get('use') == 'input':
            if look['scale'] > 1:
                return None  # training on enlarged images does not fit the GPU of the host
            align, looks = dict(scale=look['scale'], planes=look['planes']), [recorded]
    vegetation, ground = VEGETATION[len(meta['classes'])]
    return dict(looks=looks, reader=spec.get('reader', 'teacher'), align=align, bands=p['bands'],
                vegetation=vegetation, ground=list(ground), estimator=dict(ESTIMATOR),
                **(dict(fade=FADE) if spec.get('fade') else {}), **(dict(start=spec['start']) if 'start' in spec else {}))  # absent in the other arms: their settings stay as they were


def resolve(meta, arm, table=None):
    """Explicit settings of an arm on a benchmark; None if it does not apply there or repeats an earlier arm of ARMS."""
    p = plan(meta, table)
    if p['scale'] == 1 and p['planes'] == p['bands'] and not p['season']:
        return None  # same acquisition: PIC-ST is its host, there is nothing to ablate or to control
    settings = _settings(meta, arm, table)
    names = list(ARMS)
    if settings is None or any(settings == _settings(meta, other, table) for other in names[:names.index(arm)]):
        return None
    return validate(dict(settings, arm=arm))


def validate(s):
    if set(s) - {'fade', 'start'} != {'arm', 'looks', 'reader', 'align', 'bands', 'vegetation', 'ground', 'estimator'}:
        raise ValueError('Restoration settings have missing or unknown keys')
    planes = {*s['bands'], 'NIR*'}
    if s['reader'] not in ('teacher', 'source') or not s['looks'] or len(s['bands']) != 3:
        raise ValueError('Invalid restoration settings')
    for look in s['looks']:
        if (set(look) != {'scale', 'planes', 'flip', 'season'} or not 0.05 <= look['scale'] <= MAX_SCALE or
                look['season'] not in (-1, 0, 1) or type(look['flip']) is not bool or len(look['planes']) != 3 or
                not set(look['planes']) <= planes):
            raise ValueError(f'Invalid look {look}')
    if s['align'] is not None and (set(s['align']) != {'scale', 'planes'} or not 0.05 <= s['align']['scale'] <= 1 or
                                   not set(s['align']['planes']) <= planes or s['reader'] != 'teacher'):
        raise ValueError('Invalid input alignment')
    if 'fade' in s and (type(s['fade']) is not int or s['fade'] <= 0 or len(s['looks']) < 2):
        raise ValueError('Invalid schedule')
    if 'start' in s and ('fade' not in s or not 0 < s['start'] <= 1):
        raise ValueError('Invalid schedule')
    if s['vegetation'] in s['ground'] or set(s['estimator']) != set(ESTIMATOR):
        raise ValueError('Invalid season settings')
    return s


def is_recorded(look, bands):
    """The look needs no forward pass of its own: it is the image as recorded (its season shift may differ from 0)."""
    return look['scale'] == 1 and not look['flip'] and list(look['planes']) == list(bands)


def assemble(x, bands, planes):
    """Planes of the source's camera from the target's bands; x: B,3,H,W pixel values in the order `bands`."""
    if list(planes) == list(bands):
        return x
    band = {b: x[:, i] for i, b in enumerate(bands)}
    if 'NIR*' in planes:
        band['NIR*'] = band['R'] + (2 * band['G'] - band['R'] - band['B']).clamp_min(0)
    return torch.stack([band[p] for p in planes], 1).clamp(0, 255)


def restore(images, scale, planes, bands):
    """Normalised recorded images -> the normalised images with the bands reassembled and resampled by `scale`."""
    if scale == 1 and list(planes) == list(bands):
        return images
    x = assemble(_pixels(images), bands, planes)
    if scale != 1:
        size = [max(32, round(n * scale)) for n in x.shape[-2:]]
        x = F.interpolate(x, size=size, mode='bicubic', align_corners=False, antialias=True).clamp(0, 255)
    return _normalised(x)


@torch.no_grad()
def read(images, look, bands, encoder, classifier):
    """Logits of one look on the grid of the recorded images. Enlarged looks run one image at a time (memory)."""
    size = tuple(images.shape[-2:])
    out = []
    for chunk in (images.split(1) if look['scale'] > 1 else (images,)):
        x = restore(chunk, look['scale'], look['planes'], bands)
        z = classifier(encoder(x.flip(-1) if look['flip'] else x)[1], size)
        out.append(z.flip(-1) if look['flip'] else z)
    return torch.cat(out)


def combine(logits, looks, vegetation, delta, weights=None):
    """Mean probability over the looks (weights: one per look, sum 1; None: equal); logits: one tensor per look."""
    total = 0
    for i, (z, look) in enumerate(zip(logits, looks, strict=True)):
        z = z.float()
        if look['season']:
            z = z.clone()
            z[:, vegetation] += look['season'] * delta
        total = total + (z.softmax(1) if weights is None else weights[i] * z.softmax(1))
    return total / len(looks) if weights is None else total


@torch.no_grad()
def margin_drop(images, encoder, classifier, vegetation, ground, texture=0.5):
    """Drop of the vegetation margin under the leaf-off edit, on the model's own vegetation pixels (None: too few)."""
    size = tuple(images.shape[-2:])
    z = classifier(encoder(images)[1], size)
    pred = z.argmax(1)
    soil = torch.zeros_like(pred, dtype=torch.bool)
    for g in ground:
        soil |= pred == g
    a = torch.full((images.shape[0], 1, 1, 1), texture, device=images.device)
    edited, ok = leaf_off(_pixels(images), pred == vegetation, soil, a, fallback=False)
    if ok.sum() < 200:
        return None
    after = classifier(encoder(_normalised(edited))[1], size)
    return (_margin(z, vegetation) - _margin(after, vegetation))[ok][::16].float().cpu()


class LookTeacher:
    """Turns the teacher's logits on the recorded images into the log of the mean probability over all looks."""

    def __init__(self, settings, source=None):
        self.s = validate(settings)
        if (settings['reader'] == 'source') != (source is not None):
            raise ValueError("reader='source' needs the frozen source model, reader='teacher' takes none")
        self.source = source
        self.seasonal = any(look['season'] for look in settings['looks'])
        self.drops = deque(maxlen=settings['estimator']['buffer'])
        self.delta, self.last_update, self.step, self._stats = 0.0, None, 0, {}

    def attach(self, encoder):
        """Input alignment: every image this encoder (and its copies) reads is restored first."""
        align, bands = self.s['align'], self.s['bands']
        if align is not None:
            encoder.register_forward_pre_hook(
                lambda module, args: (restore(args[0], align['scale'], align['planes'], bands), *args[1:]))

    def _estimate(self, images, encoder, classifier):
        if self.source is not None:
            encoder, classifier = self.source
        drop = margin_drop(images, encoder, classifier, self.s['vegetation'], self.s['ground'],
                           self.s['estimator']['texture'])
        if drop is not None:
            self.drops.append(drop)
            # Leaf-off can only weaken the evidence for vegetation: a negative median means the edit is not informative.
            self.delta = max(0.0, float(torch.cat(list(self.drops)).median()))

    def warm_start(self, batches, encoder, classifier):
        """Fill the estimator before the first pseudo-labels are written."""
        if self.seasonal:
            for images in batches:
                self._estimate(images, encoder, classifier)

    def weights(self):
        """Weight of every look, the recorded one first: the others share what falls to 0, from 1/2 unless `start`; None: equal, all through the run."""
        if 'fade' not in self.s:
            return None
        restored = self.s.get('start', .5) * max(0., 1 - self.step / self.s['fade'])
        others = len(self.s['looks']) - 1
        return (1 - restored, *[restored / others] * others)

    def update(self, images, encoder, classifier, iteration):
        self.step = iteration
        due = self.last_update is None or iteration - self.last_update >= self.s['estimator']['update_every']
        if self.seasonal and due:
            self._estimate(images, encoder, classifier)
            self.last_update = iteration

    @torch.no_grad()
    def fuse(self, logits, images, encoder, classifier, track=False):
        """log of the mean probability over the looks (softmax gives the mean back). logits: of the recorded images."""
        reader = self.source or (encoder, classifier)
        z = [logits if is_recorded(look, self.s['bands']) else read(images, look, self.s['bands'], *reader)
             for look in self.s['looks']]
        mean = combine(z, self.s['looks'], self.s['vegetation'], self.delta, self.weights())
        if track:
            v, native = self.s['vegetation'], logits.float().softmax(1)
            a, b = native.argmax(1), mean.argmax(1)
            self._stats = dict(look_changed=(a != b).float().mean(), look_vegetation_recorded=(a == v).float().mean(),
                               look_vegetation_fused=(b == v).float().mean(),
                               look_confidence_recorded=native.amax(1).mean(), look_confidence_fused=mean.amax(1).mean())
        return mean.clamp_min(1e-8).log()

    @property
    def last_record(self):
        return dict({k: float(v) for k, v in self._stats.items()}, look_season_shift=self.delta,
                    **({} if self.weights() is None else dict(look_restored_weight=1 - self.weights()[0])))

    def state_dict(self):
        return dict(drops=list(self.drops), delta=self.delta, last_update=self.last_update, step=self.step)

    def load_state_dict(self, state):
        self.drops.clear()
        self.drops.extend(state['drops'])
        self.delta, self.last_update, self.step = state['delta'], state['last_update'], state.get('step', 0)
