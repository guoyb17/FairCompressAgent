"""Archive the exact measured implementation before any post-run software repairs."""
import argparse
import hashlib
from pathlib import Path
import time
import zipfile

from faircompressagent.experiments.protocol import ExperimentConfig, file_hash
from faircompressagent.experiments.store import RunStore, read_json


def archive_source(config):
    store = RunStore(config)
    project = Path(__file__).resolve().parents[1]
    expected = store.load('controller-frozen.json')['implementation_sha256']
    expected = {**expected, 'engine.py': store.load('frozen.json')['implementation_sha256']['engine.py']}
    archive = store.root / 'source-snapshot.zip'
    if archive.exists():
        assert file_hash(archive) == store.load('source-snapshot.json')['sha256']
        print('Verified existing source snapshot.')
        return
    assert not (store.root / 'gpu.lock').exists(), 'Wait for model jobs to finish.'
    for area, count in [('search', 24), ('online', 2)]:
        states = [read_json(p) for p in (store.root / area).glob('*/result.json')]
        assert len(states) == count and all(s['status'] in {'completed', 'failed'} for s in states)
    for name, digest in expected.items():
        assert file_hash(project / 'src/faircompressagent/experiments' / name) == digest
    paths = [project / 'pyproject.toml']
    paths += [p for p in (project / 'src').rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc']
    temporary = archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as output:
        for path in sorted(paths):
            output.write(path, path.relative_to(project).as_posix())
    temporary.replace(archive)
    with zipfile.ZipFile(archive) as saved:
        for name, digest in expected.items():
            assert hashlib.sha256(saved.read('src/faircompressagent/experiments/' + name)).hexdigest() == digest
    record = {'file': archive.name, 'sha256': file_hash(archive), 'archived_unix': time.time(),
              'verified_frozen_modules': expected, 'source_file_count': len(paths),
              'scope': 'Exact package source and pyproject after measured sessions, before post-run repairs; no credentials, images, weights or sample predictions.'}
    store.save('source-snapshot.json', record)
    print(record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/experiment.json')
    archive_source(ExperimentConfig.read(parser.parse_args().config))
