from pathlib import Path

import joblib


def generate_candidates(directory):
    candidates = []
    for path in sorted(directory.glob('*.pkl')):
        if path.name == 'cand.pkl':
            continue
        # convert.py writes marker positions; onDiskDataset resolves each
        # sample relative to the directory containing cand.pkl.
        frames = joblib.load(path)['mpos'].shape[0]
        candidates.append((path.name, frames))
    joblib.dump(candidates, directory / 'cand.pkl')


if __name__ == '__main__':
    for split in ('train', 'test'):
        generate_candidates(Path('data') / f'imdy_{split}')
