"""Measure and round-trip A100 initializer differences on a pinned CPU backend."""
import argparse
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


def run(ir, files, patches, decode, manifest_name):
    specs = json.loads((ir / manifest_name).read_text())
    patches.mkdir(exist_ok=True, parents=True)
    manifest_path = patches / 'corrections.json'
    manifest = json.loads(manifest_path.read_text()) if decode else {}
    results = {}
    for name, spec in specs.items():
        key = spec['name']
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
            packed = path.read_bytes()
            assert digest(packed) == known['patch_sha256']
            delta = np.frombuffer(zlib.decompress(packed), dtype=known['delta_dtype'])
            restored = (integers.astype(np.int64) + delta).astype(np.uint32)
            ok = digest(restored) == spec['sha256']
            results[name] = {'verified': ok, 'bytes': cpu.nbytes, 'different_cpu': False}
            if ok:
                files.mkdir(exist_ok=True, parents=True)
                tmp = files / (key + '.patching')
                restored.tofile(tmp)
                tmp.replace(files / key)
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
        jax.clear_caches()
    if decode:
        (patches / 'local_verification.json').write_text(json.dumps(results, indent=2))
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
    run(**vars(parser.parse_args()))
