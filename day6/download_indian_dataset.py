"""Build a maximum-size balanced adult Indian-labelled FairFace subset.
Uses non-streaming loading. Existing datasets are never overwritten.
Run in the root of EdgeAI_ESP32_Arduino.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

SOURCE = 'HuggingFaceM4/FairFace'
CONFIG = '0.25'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--accept-dataset-terms', action='store_true')
    p.add_argument('--train-per-class', type=int, default=None,
                   help='Optional maximum per class; default uses all balanced eligible images')
    p.add_argument('--holdout-per-class', type=int, default=None,
                   help='Optional maximum per class across validation and test combined')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if not a.accept_dataset_terms:
        p.error('Review https://github.com/joojs/fairface and obtain institutional approval first.')
    if any(v is not None and v < 2 for v in (a.train_per_class, a.holdout_per_class)):
        p.error('Optional limits must be at least 2.')
    from datasets import load_dataset
    from PIL import Image
    import io
    from datasets import Image as HFImage
    root = Path(__file__).resolve().parent / 'data'
    dest = root / 'fairface_indian'
    stage = root / 'fairface_indian.partial'
    if dest.exists() or stage.exists():
        p.error(f'{dest} or {stage} already exists. Move it to a backup location before retrying.')
    root.mkdir(exist_ok=True)
    print('Downloading / opening cached FairFace 0.25 (non-streaming)...', flush=True)
    ds = load_dataset(SOURCE, CONFIG, streaming=False)
    seen = set()
    rng = random.Random(a.seed)
    counts = {}
    available = {}
    stage.mkdir()
    for source in ('train', 'validation'):
        part = ds[source]
        # Resolve category IDs from schema rather than assuming integer ordering.
        indian = part.features['race'].str2int('Indian')
        male = part.features['gender'].str2int('Male')
        female = part.features['gender'].str2int('Female')
        allowed_ages = {part.features['age'].str2int(x) for x in
                        ('20-29', '30-39', '40-49', '50-59', '60-69', 'more than 70')}
        meta = part.select_columns(['race', 'gender', 'age'])
        groups = [[], []]
        for i, row in enumerate(meta):
            if row['race'] == indian and row['age'] in allowed_ages and row['gender'] in (male, female):
                groups[int(row['gender'] == female)].append(i)
        available[source] = list(map(len, groups))
        print(f'{source}: eligible adults before deduplication: {available[source]}', flush=True)
        # Decode only eligible images, shuffle deterministically, remove exact pixel duplicates.
        raw = part.cast_column('image', HFImage(decode=False)).select_columns(['image'])
        clean = [[], []]
        for c in (0, 1):
            rng.shuffle(groups[c])
            for i in groups[c]:
                item = raw[i]['image']
                try:
                    source_image = io.BytesIO(item['bytes']) if item['bytes'] is not None else item['path']
                    with Image.open(source_image) as im:
                        im = im.convert('RGB')
                        im.thumbnail((224, 224))
                        digest = hashlib.sha256(im.tobytes()).hexdigest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    clean[c].append(i)
                except (OSError, ValueError, TypeError) as exc:
                    print(f'Skip unreadable {source} row {i}: {exc}', flush=True)
        n = min(map(len, clean))
        cap = a.train_per_class if source == 'train' else a.holdout_per_class
        if cap is not None:
            n = min(n, cap)
        if n < 2:
            raise RuntimeError(f'Not enough usable balanced samples for {source}: {list(map(len, clean))}')
        splits = [('train', 0, n)] if source == 'train' else [('val', 0, n//2), ('test', n//2, n)]
        for split, start, end in splits:
            counts[split] = [0, 0]
            for c in (0, 1):
                folder = stage / split / f'class_{c}'
                folder.mkdir(parents=True)
                for j, i in enumerate(clean[c][start:end]):
                    item = raw[i]['image']
                    source_image = io.BytesIO(item['bytes']) if item['bytes'] is not None else item['path']
                    with Image.open(source_image) as im:
                        im = im.convert('RGB')
                        im.thumbnail((224, 224))
                        im.save(folder / f'{j:06d}.jpg', quality=95)
                    counts[split][c] += 1
                print(f'{split}/class_{c}: {counts[split][c]} saved', flush=True)
    info = {'source': SOURCE, 'config': CONFIG, 'license': 'CC BY 4.0',
            'race_filter': 'Indian (dataset annotation)', 'age_filter': '20+',
            'labels': {'class_0': 'Male (dataset annotation)', 'class_1': 'Female (dataset annotation)'},
            'counts': counts, 'eligible_before_deduplication': available, 'seed': a.seed,
            'limitation': 'Labels are appearance annotations, not identities or nationality. Exact pixel duplicates filtered; subject-disjoint splits cannot be guaranteed. Validation and test are separate portions of the original validation split.'}
    (stage / 'dataset_info.json').write_text(json.dumps(info, indent=2))
    stage.rename(dest)
    print('Dataset ready:', dest, counts, flush=True)
    print('Total images:', sum(map(sum, counts.values())), flush=True)


if __name__ == '__main__':
    main()
