#!/usr/bin/env python3
"""Download the public data bundle from Hugging Face and unpack it into ./data (HF_TOKEN is used if set).

  python download_data.py                # rs_bench_v2 (5 benchmarks, dev/test splits) + weights: what run_all.sh uses
  python download_data.py --set v1       # the earlier single-benchmark bundle (legacy run.py)

Backup when Hugging Face downloads are blocked (e.g. a firewall): copy the dataset files into one folder by any other
route, then `python download_data.py --from-dir that/folder`. Files found there are used instead of downloading;
every file is still checked against its SHA-256."""
import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = 'kuan2/picst-rs-sfda-data'
# Public pretrained weights, fetched from their original publishers and checked byte for byte.
WEIGHTS = {
    'mit_b2_20220624-66e8bf70.pth': ('https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segformer/mit_b2_20220624-66e8bf70.pth',
                                     '66e8bf7068891148bc097433ddf8e55e690b6f9e17f543edb405f1112b8d330e'),
    'RealESRGAN_x4plus.pth': ('https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
                              '4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1'),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def extract(path, name, digest, data_dir):
    marker = data_dir/f'.{name}.extracted'
    if marker.exists() and marker.read_text() == digest:
        return
    with zipfile.ZipFile(path) as z:
        for member in z.infolist():  # refuse paths that escape the data directory
            if not (data_dir/member.filename).resolve().is_relative_to(data_dir.resolve()):
                raise RuntimeError(f'Unsafe path in {name}: {member.filename}')
        z.extractall(data_dir)
    marker.write_text(digest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--set', choices=('v2', 'v1'), default='v2')
    ap.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent/'data')
    ap.add_argument('--only', nargs='*', help='subset of file names (default: all of the set)')
    ap.add_argument('--from-dir', type=Path, help='folder with already-copied dataset files (used before downloading)')
    a = ap.parse_args()
    a.data_dir.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        local = a.from_dir and (a.from_dir/Path(name).name)
        if local and local.is_file():
            return local
        return Path(hf_hub_download(REPO, name, repo_type='dataset'))

    if a.set == 'v1':
        sums = {n: (n, i['sha256']) for n, i in json.loads(fetch('SHA256SUMS.json').read_text()).items()}
    else:
        v2 = json.loads(fetch('rs_bench_v2/SHA256SUMS_v2.json').read_text())
        sums = {n: (f'rs_bench_v2/{n}', i['sha256']) for n, i in v2.items()}
        sums['source_40000.pth'] = ('source_40000.pth', json.loads(fetch('SHA256SUMS.json').read_text())['source_40000.pth']['sha256'])
    for name, (remote, digest) in sums.items():
        if a.only and name not in a.only:
            continue
        path = fetch(remote)
        if sha256(path) != digest:
            raise RuntimeError(f'Checksum mismatch for {name}')
        if name.endswith('.zip'):
            extract(path, name, digest, a.data_dir)
        else:
            target = a.data_dir/name
            if not target.exists() or sha256(target) != digest:
                shutil.copyfile(path, target)
        print('ok', name, flush=True)
    if a.set == 'v2':
        for name, (url, digest) in WEIGHTS.items():
            if a.only and name not in a.only:
                continue
            target = a.data_dir/name
            local = a.from_dir and (a.from_dir/name)
            if not target.exists() or sha256(target) != digest:
                if local and local.is_file():
                    shutil.copyfile(local, target)
                else:
                    urllib.request.urlretrieve(url, target)
            if sha256(target) != digest:
                raise RuntimeError(f'Checksum mismatch for {name} ({url})')
            print('ok', name, flush=True)
    print('Data ready in', a.data_dir)


if __name__ == '__main__':
    main()
