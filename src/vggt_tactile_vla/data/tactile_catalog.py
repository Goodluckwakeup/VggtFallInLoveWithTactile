"""Direct replay selection shared by preparation and full training."""
from pathlib import Path
from collections import Counter
import errno
import h5py

POLICY = 'direct-tactile-v1'
FIELDS = ('tacmap', 'contact_mask', 'distance_along_normal_m')


def direct(path):
    p = Path(path)
    return (len(p.parts) == 4 and p.parts[0] == 'dataset' and p.parts[1] != '..'
            and p.parts[2] == 'replay-generalization' and p.match('episode_*.hdf5'))


def inspect_episode(path, robots):
    with h5py.File(path, 'r') as f:
        key = f['meta/robot_key'].asstr()[()]
        sites = [s['name'] for hand in robots[key]['sites'] for s in hand if s]
        frames = len(f['robot/qpos'])
        tactile = f['robot/tactile']
        for field in FIELDS:
            group = tactile[field]
            if not isinstance(group, h5py.Group):
                raise ValueError(f'expected tactile group {field}')
            for site in sites:
                d = group[site]
                if not isinstance(d, h5py.Dataset) or d.ndim != 3 or not frames or len(d) != frames:
                    raise ValueError(f'invalid tactile shape {field}/{site}')
                # Probe payload, not just dataset names. Training reads distances in full.
                d[0, 0, 0]
        return key


def check_storage(root, error):
    # An unavailable mount is not evidence of thousands of bad samples.
    if getattr(error, 'errno', None) in (errno.ENOSPC, errno.EROFS, errno.EDQUOT):
        raise error
    (root / 'dataset').stat()


def screen(catalog, root, robots):
    accepted, rejected = [], []
    for entry in catalog['files']:
        name = entry['path']
        if not direct(name):
            continue
        path = root / name
        try:
            stat = path.stat()
            if stat.st_size != entry['size']:
                raise ValueError(f"size {stat.st_size}, expected {entry['size']}")
            key = inspect_episode(path, robots)
            accepted.append(dict(entry, robot=key, mtime_ns=stat.st_mtime_ns))
        except (OSError, KeyError, ValueError, TypeError, IndexError, RuntimeError) as error:
            check_storage(root, error)
            rejected.append(dict(path=name, error=str(error)))
    return dict(catalog, policy=POLICY, files=accepted), rejected


def summary(files):
    return dict(sorted(Counter(Path(x['path']).parts[1] for x in files).items()))


def validate_manifest(manifest):
    if manifest.get('policy') != POLICY:
        raise ValueError('Old training manifest; rerun portable_server.py prepare')
    for row in manifest['episodes']:
        p = Path(row['source'])
        if len(p.parts) < 4 or not direct(Path(*p.parts[-4:])) or p.parts[-3] != row['task']:
            raise ValueError(f'Non-direct replay in training manifest: {p}')
