#!/usr/bin/env python3
"""
eupp_download.py - inputs of the second case study (EUPPBench / ESSD benchmark, Demaeyer et al. 2023)
=====================================================================================================================
Downloads, without computing anything:
  outputs  : ESSD-benchmark-output-data.zip (Zenodo 7798350, CC BY 4.0), checked against the MD5 of the record;
  stations : from EUPPBench-stations.zip (Zenodo 7708362, 17.5 GB) only the members that hold 2 m temperature
             OBSERVATIONS and their coordinates (forecast and reforecast periods), read by HTTP ranges.
Nothing is redistributed; the destination is git-ignored.

  python code/local_experiments/eupp_download.py --dest data/external/eupp
"""
import argparse
import hashlib
import io
import json
import os
import urllib.request
import zipfile

API = 'https://zenodo.org/api/records/{}'
# stores of observations; pressure/ensemble stores are skipped
PREFIXES = ('stations_forecasts_observations_surface_', 'stations_reforecasts_observations_surface_')
SKIP = 'postprocessed'       # accumulated / gust variables, not needed
DROP_VARS = None             # every array of these small stores is kept (tens of MB in total)


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, headers={'Range': 'bytes=0-0'})) as r:
            assert r.status == 206, 'server does not support ranges'
            self.size = int(r.headers['Content-Range'].split('/')[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{self.pos + n - 1}'})
        with urllib.request.urlopen(req) as r:
            d = r.read()
        b[:len(d)] = d
        self.pos += len(d)
        return len(d)


def record(rid):
    with urllib.request.urlopen(API.format(rid)) as r:
        return json.load(r)


def fetch(url, path, md5):
    h, done = hashlib.md5(), 0
    with urllib.request.urlopen(url) as r, open(path, 'wb') as fh:
        while chunk := r.read(1 << 22):
            fh.write(chunk)
            h.update(chunk)
            done += len(chunk)
            if done % (1 << 28) < (1 << 22):
                print(f'{done / 1e9:.1f} GB', flush=True)
    assert h.hexdigest() == md5, f'MD5 of {path} differs from the record'


def safe_extract(z, name, dest):
    out = os.path.abspath(os.path.join(dest, name))
    assert out.startswith(os.path.abspath(dest) + os.sep), name
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with z.open(name) as src, open(out, 'wb') as fh:
        fh.write(src.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', default=os.path.join('data', 'external', 'eupp'))
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    log = {}
    rec = record(7798350)
    for f in rec['files']:
        path = os.path.join(a.dest, f['key'])
        if not os.path.exists(path):
            fetch(f['links']['self'], path, f['checksum'].split(':')[1])
        log[f['key']] = f['checksum']
    with zipfile.ZipFile(os.path.join(a.dest, 'ESSD-benchmark-output-data.zip')) as z:
        for i in z.infolist():
            out = os.path.join(a.dest, 'outputs', i.filename)
            if not os.path.exists(out) and not i.is_dir():
                safe_extract(z, i.filename, os.path.join(a.dest, 'outputs'))
    rec = record(7708362)
    f = next(x for x in rec['files'] if x['key'] == 'EUPPBench-stations.zip')
    log[f['key'] + ' (members only)'] = f['checksum']
    z = zipfile.ZipFile(io.BufferedReader(RangeFile(f['links']['self']), 1 << 20))
    names = [i.filename for i in z.infolist()
             if i.filename.startswith(PREFIXES) and SKIP not in i.filename and not i.is_dir()]
    root = os.path.join(a.dest, 'stations')
    for k, n in enumerate(names):
        if not os.path.exists(os.path.join(root, n)):
            safe_extract(z, n, root)      # zipfile checks the CRC of every member
        if k % 500 == 0:
            print(f'{k}/{len(names)} members', flush=True)
    log['station_members'] = len(names)
    with open(os.path.join(a.dest, 'download_log.json'), 'w', encoding='utf-8') as fh:
        json.dump(log, fh, indent=1)
    print(log)


if __name__ == '__main__':
    main()
