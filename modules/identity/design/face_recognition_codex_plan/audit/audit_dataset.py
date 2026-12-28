#!/usr/bin/env python3
"""Read-only ZIP audit for an identity-folder image dataset.

Requires Pillow, NumPy and SciPy. This script does not extract or modify images.
Perceptual hashes identify review candidates only; they are not deletion rules.
Usage: python audit_dataset.py --zip archive.zip --out audit --seed 20261201
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, io, json, math, platform, random, sys, zipfile
from pathlib import Path, PurePosixPath
import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageOps
import scipy
from scipy.fft import dct


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def digest_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def phash64(im):
    # DCT-II on a 32x32 grayscale image, first 8x8 coefficients,
    # median threshold INCLUDING DC, matching the common imagehash convention.
    a = np.asarray(im.convert('L').resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    a = dct(dct(a, axis=0), axis=1)[:8, :8]
    bits = (a > np.median(a)).ravel()
    return int.from_bytes(np.packbits(bits).tobytes(), 'big')


def dhash64(im):
    a = np.asarray(im.convert('L').resize((9, 8), Image.Resampling.LANCZOS))
    bits = (a[:, 1:] > a[:, :-1]).ravel()
    return int.from_bytes(np.packbits(bits).tobytes(), 'big')


class BKTree:
    def __init__(self):
        self.root = None

    def insert(self, value, idx):
        if self.root is None:
            self.root = [value, [idx], {}]
            return
        node = self.root
        while True:
            dist = (node[0] ^ value).bit_count()
            if dist == 0:
                node[1].append(idx)
                return
            if dist not in node[2]:
                node[2][dist] = [value, [idx], {}]
                return
            node = node[2][dist]

    def query(self, value, radius):
        if self.root is None:
            return []
        ans, stack = [], [self.root]
        while stack:
            node = stack.pop()
            dist = (node[0] ^ value).bit_count()
            if dist <= radius:
                ans.extend((idx, dist) for idx in node[1])
            lo, hi = dist - radius, dist + radius
            stack.extend(child for edge, child in node[2].items() if lo <= edge <= hi)
        return ans


def percentiles(values):
    a = np.asarray(values)
    return {key: float(v) for key, v in zip(['min', 'p05', 'p25', 'median', 'p75', 'p95', 'max'], np.percentile(a, [0, 5, 25, 50, 75, 95, 100]))}


def contact_sheet(z, rows, path, title, columns=7, cellw=180, cellh=202):
    nrows = math.ceil(len(rows) / columns)
    sheet = Image.new('RGB', (columns * cellw, nrows * cellh + 40), '#ffffff')
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 12), title, fill='#111111')
    for i, row in enumerate(rows):
        with Image.open(io.BytesIO(z.read(row['zip_path']))) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            im.thumbnail((cellw - 10, cellh - 34))
            x = (i % columns) * cellw + (cellw - im.width) // 2
            y = (i // columns) * cellh + 40
            sheet.paste(im, (x, y))
            draw.text(((i % columns) * cellw + 5, y + cellh - 29), f"class {row['class_id']:03d} | {row['sample_id'][-8:]}", fill='#111111')
            draw.text(((i % columns) * cellw + 5, y + cellh - 15), f"{row['width']}x{row['height']}", fill='#555555')
    sheet.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--seed', type=int, default=20261201)
    ap.add_argument('--phash-radius', type=int, default=4)
    ap.add_argument('--skip-contact-sheets', action='store_true', help='Skip optional JPG review sheets; audit CSV/JSON outputs are unchanged.')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows, errors = [], []
    with zipfile.ZipFile(args.zip) as z:
        infos = sorted([i for i in z.infolist() if not i.is_dir()], key=lambda x: x.filename)
        image_infos = [i for i in infos if Path(i.filename).suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp')]
        labels = sorted({str(PurePosixPath(i.filename).parent) for i in image_infos})
        label2id = {s: k for k, s in enumerate(labels)}
        for i, info in enumerate(image_infos):
            label = str(PurePosixPath(info.filename).parent)
            row = dict(sample_id='img_' + hashlib.sha256(info.filename.encode()).hexdigest()[:16],
                       class_id=label2id[label], class_folder=PurePosixPath(label).name,
                       zip_path=info.filename, bytes=info.file_size, status='ok')
            try:
                raw = z.read(info)
                row['sha256_bytes'] = hashlib.sha256(raw).hexdigest()
                # Force full decode. ZIP CRC is also checked by zipfile.read.
                with Image.open(io.BytesIO(raw)) as im:
                    im.load()
                    row.update(mode=im.mode, raw_width=im.width, raw_height=im.height,
                               exif_orientation=int(im.getexif().get(274, 1)))
                    rgb = ImageOps.exif_transpose(im).convert('RGB')
                    row.update(width=rgb.width, height=rgb.height,
                               min_side=min(rgb.size), max_side=max(rgb.size),
                               aspect_ratio=rgb.width / rgb.height)
                    row['sha256_pixels'] = hashlib.sha256(f'{rgb.width}x{rgb.height}|RGB|'.encode() + rgb.tobytes()).hexdigest()
                    row['phash64'] = f'{phash64(rgb):016x}'
                    row['dhash64'] = f'{dhash64(rgb):016x}'
            except Exception as exc:
                row['status'] = 'error'
                row['error'] = str(exc)
                errors.append(dict(row))
            rows.append(row)
            if (i + 1) % 2000 == 0:
                print(f'Decoded {i + 1}/{len(image_infos)}', flush=True)
        valid = [r for r in rows if r['status'] == 'ok']
        fields = ['sample_id','class_id','class_folder','zip_path','bytes','status','mode','raw_width','raw_height','exif_orientation','width','height','min_side','max_side','aspect_ratio','sha256_bytes','sha256_pixels','phash64','dhash64','error']
        write_csv(args.out / 'image_manifest.csv', rows, fields)
        class_rows = []
        for class_id, label in enumerate(labels):
            rr = [r for r in rows if r['class_id'] == class_id]
            vv = [r for r in rr if r['status'] == 'ok']
            class_rows.append(dict(class_id=class_id, class_folder=PurePosixPath(label).name, images=len(rr), decodable=len(vv), min_side_min=min((r['min_side'] for r in vv), default=None), min_side_median=float(np.median([r['min_side'] for r in vv])) if vv else None, unique_bytes=len({r['sha256_bytes'] for r in vv}), unique_pixels=len({r['sha256_pixels'] for r in vv})))
        write_csv(args.out / 'per_class.csv', class_rows, list(class_rows[0]))
        dup_rows, dup_stats = [], {}
        for kind in ('bytes','pixels'):
            groups = collections.defaultdict(list)
            for r in valid:
                groups[r[f'sha256_{kind}']].append(r)
            du = [v for v in groups.values() if len(v) > 1]
            cross = [v for v in du if len({r['class_id'] for r in v}) > 1]
            dup_stats[kind] = dict(groups=len(du), involved_images=sum(len(g) for g in du), redundant_images=sum(len(g)-1 for g in du), cross_label_groups=len(cross), cross_label_involved_images=sum(len(g) for g in cross), largest_group=max((len(g) for g in du), default=0))
            for gid, g in enumerate(du):
                for r in g:
                    dup_rows.append(dict(kind=kind,group_id=f'{kind}_{gid:05d}',group_size=len(g),cross_label=int(len({x['class_id'] for x in g})>1),sample_id=r['sample_id'],class_id=r['class_id'],zip_path=r['zip_path']))
        write_csv(args.out / 'exact_duplicates.csv', dup_rows, ['kind','group_id','group_size','cross_label','sample_id','class_id','zip_path'])
        print('Exact duplicate summary: ' + json.dumps(dup_stats), flush=True)
        tree = BKTree()
        near_rows, near_indices = [], []
        for i, row in enumerate(valid):
            p = int(row['phash64'], 16)
            for j, dist in tree.query(p, args.phash_radius):
                other = valid[j]
                if row['sha256_pixels'] == other['sha256_pixels']:
                    continue
                dd = (int(row['dhash64'],16) ^ int(other['dhash64'],16)).bit_count()
                near_rows.append(dict(sample_id_a=other['sample_id'],sample_id_b=row['sample_id'],class_id_a=other['class_id'],class_id_b=row['class_id'],cross_label=int(row['class_id'] != other['class_id']),phash_distance=dist,dhash_distance=dd,path_a=other['zip_path'],path_b=row['zip_path']))
                near_indices.append((j, i, dist, dd, row['class_id'] != other['class_id']))
            tree.insert(p, i)
            if (i+1)%3000 == 0:
                print(f'Near duplicate search {i+1}/{len(valid)}, candidate pairs {len(near_rows)}', flush=True)
        near_rows.sort(key=lambda r: (r['phash_distance'], r['dhash_distance'], r['sample_id_a'], r['sample_id_b']))
        write_csv(args.out / 'near_duplicate_candidates.csv', near_rows, ['sample_id_a','sample_id_b','class_id_a','class_id_b','cross_label','phash_distance','dhash_distance','path_a','path_b'])
        per_class_counts = [r['images'] for r in class_rows]
        summary = dict(
            source=dict(filename=args.zip.name,size_bytes=args.zip.stat().st_size,sha256=digest_file(args.zip),archive_files=len(infos),archive_images=len(image_infos),archive_other_files=len(infos)-len(image_infos),uncompressed_bytes=sum(i.file_size for i in infos)),
            audit=dict(seed=args.seed,python=platform.python_version(),pillow=PIL.__version__,numpy=np.__version__,scipy=scipy.__version__,full_pixel_decode=True,exif_transpose_before_pixel_hash=True,method='All image entries are read directly from ZIP without modification. SHA-256 bytes and size-tagged EXIF-normalized RGB pixel SHA-256. pHash64 uses 32x32 grayscale Lanczos, unnormalized separable DCT-II, first 8x8, median including DC. dHash64 uses 9x8 grayscale Lanczos, adjacent right>left comparison. BK-tree finds all pHash Hamming distances <= radius. Exact RGB duplicates excluded from near-candidate list.'),
            identity_count=len(labels),image_count=len(rows),decodable_count=len(valid),decode_error_count=len(errors),decode_errors=errors,
            images_per_identity=dict(mean=float(np.mean(per_class_counts)),std=float(np.std(per_class_counts)),max_min_ratio=max(per_class_counts)/min(per_class_counts),**percentiles(per_class_counts)),
            modes=dict(collections.Counter(r['mode'] for r in valid)),exif_orientations=dict(collections.Counter(r['exif_orientation'] for r in valid)),
            dimensions=dict(width=percentiles([r['width'] for r in valid]),height=percentiles([r['height'] for r in valid]),min_side=percentiles([r['min_side'] for r in valid]),max_side=percentiles([r['max_side'] for r in valid]),aspect_ratio=percentiles([r['aspect_ratio'] for r in valid]),common_sizes=[dict(width=k[0],height=k[1],count=v) for k,v in collections.Counter((r['width'],r['height']) for r in valid).most_common(12)],min_side_less_than={str(t):sum(r['min_side']<t for r in valid) for t in [32,48,64,80,96,112,128,160,224]},extreme_aspect_ratio_count=sum(r['aspect_ratio']<0.5 or r['aspect_ratio']>2 for r in valid)),
            exact_duplicates=dup_stats,
            near_duplicate_candidates=dict(phash_radius=args.phash_radius,pairs=len(near_rows),within_label_pairs=sum(not r['cross_label'] for r in near_rows),cross_label_pairs=sum(r['cross_label'] for r in near_rows),involved_images=len({r[k] for r in near_rows for k in ('sample_id_a','sample_id_b')}),phash_distance_counts=dict(collections.Counter(r['phash_distance'] for r in near_rows)),pairs_also_dhash_le_4=sum(r['dhash_distance']<=4 for r in near_rows),warning='Review candidates only. Perceptual-hash proximity is neither proof of shared source images nor proof of identity-label errors. No deletion has been performed.'),
            limitations=['No face detection or landmark alignment was run.','No visual identity verification or label correction was performed.','Perceptual hashing can miss crop/pose/lighting variants and can return false positives.','Celebrity-folder labels are source annotations, not identities inferred from image contents.','Filename trailing numeric tokens were not assumed to identify original source photographs.']
        )
        (args.out/'audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        # Optional visual review only; not used in the numeric audit.
        if args.skip_contact_sheets:
            print(json.dumps(summary,ensure_ascii=False,indent=2), flush=True)
            return
        # One seeded random sample for every class, on three compact sheets.
        stratified = [rng.choice([r for r in valid if r['class_id']==k]) for k in range(len(labels))]
        for page, start in enumerate(range(0,len(stratified),35),1):
            contact_sheet(z,stratified[start:start+35],args.out/f'samples_{page}.jpg',f'Seeded stratified samples | one image per class | page {page} | seed {args.seed}')
        chosen = sorted(near_indices,key=lambda t:(not t[4],t[2],t[3]))[:24]
        if chosen:
            pairs = [valid[i] for a,b,*_ in chosen for i in (a,b)]
            contact_sheet(z,pairs,args.out/'near_duplicate_review.jpg','Near-duplicate review candidates | adjacent images form a pair | not confirmed duplicates',columns=8,cellw=160,cellh=184)
        tiny = sorted(valid,key=lambda r:(r['min_side'],r['width']*r['height']))[:35]
        contact_sheet(z,tiny,args.out/'smallest_images.jpg','Smallest source images by minimum side | no upscaling',columns=7)
        print(json.dumps(summary,ensure_ascii=False,indent=2), flush=True)


if __name__ == '__main__':
    main()
