"""Measure and round-trip A100 initializer differences on a pinned CPU backend."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import zlib

import jax
from jax import export
import jax.numpy as jnp
import numpy as np


def digest(x):
    return hashlib.sha256(x).hexdigest()


def run(ir, files, patches, decode, manifest_name, key_only=None):
    specs = json.loads((ir / manifest_name).read_text())
    patches.mkdir(exist_ok=True, parents=True)
    manifest_path = patches / 'corrections.json'
    manifest = json.loads(manifest_path.read_text()) if decode else {}
    results = {}
    for name, spec in specs.items():
        key = spec['name']
        if key_only is not None and key_only != key:
            continue
        model = export.deserialize(bytearray((ir / (key + '.jax')).read_bytes()))
        cpu = np.ascontiguousarray(jax.jit(model.call)(jnp.uint32(11))).reshape(-1)
        assert cpu.dtype == np.float32 and cpu.nbytes == spec['bytes']
        integers = cpu.view(np.uint32)
        path = patches / (key + '.correction')
        if decode:
            known = manifest[name]
            if digest(cpu) != known['cpu_sha256']:
                results[name] = {'verified': False, 'different_cpu': True}
                continue
            dtype = np.dtype(known['delta_dtype'])
            files.mkdir(exist_ok=True, parents=True)
            tmp = files / (key + '.patching')
            sha_packed, sha_result = hashlib.sha256(), hashlib.sha256()
            decoder = zlib.decompressobj()
            start, remaining = 0, b''
            with path.open('rb') as src, tmp.open('wb') as dest:
                while compressed := src.read(1 << 20):
                    sha_packed.update(compressed)
                    while compressed:
                        data = remaining + decoder.decompress(compressed, 4 << 20)
                        compressed = decoder.unconsumed_tail
                        consumed = (len(data) // dtype.itemsize) * dtype.itemsize
                        remaining = data[consumed:]
                        delta = np.frombuffer(data, dtype=dtype, count=consumed // dtype.itemsize)
                        stop = start + len(delta)
                        restored = (integers[start:stop].astype(np.int64) + delta).astype(np.uint32)
                        dest.write(restored.tobytes())
                        sha_result.update(restored)
                        start = stop
            assert not remaining and decoder.eof and start == len(integers)
            assert sha_packed.hexdigest() == known['patch_sha256']
            ok = sha_result.hexdigest() == spec['sha256']
            results[name] = {'verified': ok, 'bytes': cpu.nbytes, 'different_cpu': False}
            if ok:
                tmp.replace(files / key)
            else:
                tmp.unlink()
        else:
            gpu = np.memmap(files / key, mode='r', dtype=np.float32)
            assert digest(gpu) == spec['sha256']
            chunks = range(0, len(integers), 1 << 20)
            def difference(i):
                s = slice(i, i + (1 << 20))
                return gpu[s].view(np.uint32).astype(np.int64) - integers[s].astype(np.int64)
            max_value = 0
            different = 0
            max_error = 0.0
            for i in chunks:
                d = difference(i)
                max_value = max(max_value, abs(int(d.min())), abs(int(d.max())))
                different += int(np.count_nonzero(d))
                max_error = max(max_error, float(np.max(np.abs(cpu[i:i+len(d)] - gpu[i:i+len(d)]))))
            dtype = next(t for t in (np.int8, np.int16, np.int32, np.int64)
                         if np.iinfo(t).max >= max_value)
            encoder = zlib.compressobj(5)
            tmp = path.with_suffix('.partial')
            with tmp.open('wb') as output:
                for i in chunks:
                    output.write(encoder.compress(difference(i).astype(dtype).tobytes()))
                output.write(encoder.flush())
            tmp.replace(path)
            with path.open('rb') as f:
                patch_sha = hashlib.file_digest(f, 'sha256').hexdigest()
            manifest[name] = {'cpu_sha256': digest(cpu), 'gpu_sha256': spec['sha256'],
                              'patch_sha256': patch_sha, 'delta_dtype': np.dtype(dtype).str,
                              'total_bytes': cpu.nbytes, 'patch_bytes': path.stat().st_size,
                              'different_coordinates': different, 'max_abs_error': max_error,
                              'max_integer_difference': max_value}
            part = manifest_path.with_suffix('.part')
            part.write_text(json.dumps(manifest, indent=2)); part.replace(manifest_path)
        del integers, cpu, model
        jax.clear_caches()
        gc.collect()
    if decode:
        target = patches / (key_only + '.verified.json' if key_only is not None else 'local_verification.json')
        target.write_text(json.dumps(results, indent=2))
        print('Exact local leaves', sum(v['verified'] for v in results.values()), '/', len(results))
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print('Correction and original bytes', sum(r['patch_bytes'] for r in manifest.values()),
              sum(r['total_bytes'] for r in manifest.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('ir', 'files', 'patches'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--decode', action='store_true')
    parser.add_argument('--manifest-name', default='sample.json')
    parser.add_argument('--key-only')
    run(**vars(parser.parse_args()))
