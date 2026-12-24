"""Summarize complete cumulative Qwen4Exp route snapshots, using only the standard library."""

import argparse
import csv
import math
import re
import sys
from pathlib import Path


def records(path):
    # Windows PowerShell may write a BOM and wrap the histogram mid-number.
    with path.open('rb') as f:
        encoding = 'utf-16' if f.read(2) in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig'
    with path.open(encoding=encoding, errors='replace') as f:
        pending = ''
        for line in f:
            line = re.sub(r'\x1b\[[0-9;]*m', '', line).strip()
            match = re.search(r'MoE (routes|hot|counts): ', line)
            if match:
                if pending:
                    yield pending
                pending = line[match.start():]
            elif pending.startswith('MoE counts:') and re.fullmatch(r'[0-9,]+', line):
                pending += line
            elif pending:
                yield pending
                pending = ''
        if pending:
            yield pending


def snapshots(path, ctx=None, windows=None):
    latest = {}
    previous_top = {}
    current = None
    skipped = 0
    for line in records(path):
        fields = dict(re.findall(r'(\w+)=([^ ]+)', line))
        if not fields.get('ctx', '').isdecimal():
            continue
        if ctx is None:
            ctx = int(fields['ctx'])
        if int(fields['ctx']) != ctx:
            continue
        if line.startswith('MoE routes: enabled'):
            # A new process can reuse the same context number in an appended log.
            latest.clear()
            previous_top.clear()
            if windows is not None:
                windows.clear()
            current = None
            continue
        if line.startswith('MoE routes:'):
            if current is not None:
                skipped += 1
            current = None
            if (fields.get('full') == '1' and fields.get('phase') in ('prefill', 'decode')
                    and all(fields.get(k, '').isdecimal() for k in ('snap', 'tokens', 'layers', 'experts'))
                    and 0 < int(fields['layers']) <= 512 and 0 < int(fields['experts']) <= 1024):
                current = (fields, {}, {})
            continue
        if current is None:
            continue
        header, hot, hist = current
        if fields.get('snap') != header['snap'] or not fields.get('layer', '').isdecimal():
            continue
        il = int(fields['layer'])
        if line.startswith('MoE hot:'):
            if fields.get('phase') == header['phase'] and all(fields.get(k, '').isdecimal() for k in ('rows', 'picks', 'invalid')):
                hot[il] = fields
        elif il in hot:
            counts = fields.get('counts', '').split(',')
            if len(counts) != int(header['experts']) or not all(c.isdecimal() and len(c) <= 20 for c in counts):
                continue
            counts = list(map(int, counts))
            rows = int(hot[il]['rows'])
            if (hot[il]['invalid'] != '0' or sum(counts) != int(hot[il]['picks'])
                    or not sum(counts) or max(counts) > rows or rows > int(header['tokens'])):
                continue
            hist[il] = (rows, counts)
            if len(hist) == int(header['layers']):
                if windows is not None:
                    previous = latest.get(header['phase'], (None, {}))[1]
                    add_window(windows, previous_top, header, previous, hist)
                latest[header['phase']] = (header, hist)
                current = None
    if skipped or current:
        print(f'Warning: ignored {skipped + int(current is not None)} incomplete or invalid snapshots.', file=sys.stderr)
    if not latest:
        raise ValueError('No complete snapshots. Enable LLAMA_MOE_STATS_EVERY and LLAMA_MOE_STATS_FULL=1.')
    return latest


def ranking(counts):
    return sorted(range(len(counts)), key=lambda i: (-counts[i], i))


def add_window(windows, previous_top, header, previous, hist):
    for il, (rows, counts) in sorted(hist.items()):
        old_rows, old = previous.get(il, (0, [0] * len(counts)))
        delta = [n - m for n, m in zip(counts, old)]
        if len(counts) != len(old) or rows < old_rows or min(delta) < 0 or max(delta) > rows - old_rows:
            raise ValueError('Non-cumulative snapshots. Use a single run and a single context.')
        total = sum(delta)
        if not total:
            continue
        top = [i for i in ranking(delta) if delta[i]][:8]
        key = header['phase'], il
        prior = previous_top.get(key)
        previous_top[key] = top
        windows.append(dict(ctx=header['ctx'], snap=header['snap'], phase=header['phase'], layer=il,
                            rows=rows - old_rows, picks=total, top8_ids=' '.join(map(str, top)),
                            top8_pct=round(100 * sum(delta[i] for i in top) / total, 3),
                            prev_top8_pct=round(100 * sum(delta[i] for i in prior) / total, 3) if prior else '',
                            shared_prev_top8=len(set(prior).intersection(top)) if prior else ''))


def rank_fit(positive):
    # Descriptive regression on observed positive counts, not a power-law hypothesis test.
    if len(positive) < 3 or positive[0] == positive[-1]:
        return '', ''
    x = [math.log(i + 1) for i in range(len(positive))]
    y = [math.log(c) for c in positive]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    xx = sum((a - mx) ** 2 for a in x)
    yy = sum((b - my) ** 2 for b in y)
    if not yy:
        return '', ''
    xy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return round(-xy / xx, 5), round(xy * xy / (xx * yy), 5)


def summarize(counts, prompt=None):
    order = [i for i in ranking(counts) if counts[i]]
    positive = [counts[i] for i in order]
    total = sum(positive)
    cumulative = []
    running = 0
    for n in positive:
        running += n
        cumulative.append(running)
    entropy = -sum(c / total * math.log(c / total) for c in positive)
    alpha, r2 = rank_fit(positive)
    result = dict(active=len(order), effective_experts=round(math.exp(entropy), 2),
                  rank_alpha=alpha, rank_r2=r2, top8_ids=' '.join(map(str, order[:8])))
    for k in (8, 16, 32):
        result[f'top{k}_pct'] = round(100 * sum(positive[:k]) / total, 3)
    for pct in (50, 80, 90):
        result[f'n{pct}'] = next(i + 1 for i, n in enumerate(cumulative) if 100 * n >= pct * total)
    result.update(shared_top8='', prefill_top8_decode_pct='')
    if prompt is not None and len(prompt) == len(counts):
        pp = [i for i in ranking(prompt) if prompt[i]][:8]
        result['shared_top8'] = len(set(pp).intersection(order[:8]))
        result['prefill_top8_decode_pct'] = round(100 * sum(counts[i] for i in pp) / total, 3)
    return result


def export(latest, windows, out):
    out.mkdir(parents=True, exist_ok=True)
    layers = []
    with (out / 'experts.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['ctx', 'snap', 'phase', 'layer', 'rank', 'expert', 'count', 'share_pct', 'selected_rows_pct'])
        for phase, (header, hist) in latest.items():
            print(f"ctx={header['ctx']} snap={header['snap']} {phase} tokens={header['tokens']} layers={len(hist)}")
            for il, (rows, counts) in sorted(hist.items()):
                total = sum(counts)
                pp = latest.get('prefill', (None, {}))[1].get(il) if phase == 'decode' else None
                stats = summarize(counts, pp[1] if pp else None)
                layers.append(dict(ctx=header['ctx'], snap=header['snap'], phase=phase, layer=il,
                                   rows=rows, picks=total, experts=len(counts), **stats))
                print(f"  L{il:02} rows={rows} top8={stats['top8_pct']:.2f}% n80={stats['n80']} "
                      f"effective={stats['effective_experts']} ids={stats['top8_ids']}")
                for rank, i in enumerate(ranking(counts), 1):
                    writer.writerow([header['ctx'], header['snap'], phase, il, rank, i, counts[i],
                                     round(100 * counts[i] / total, 5), round(100 * counts[i] / rows, 5)])
    for filename, data in [('layers.csv', layers), ('windows.csv', windows)]:
        with (out / filename).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(f'Wrote layers.csv, experts.csv and windows.csv in {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--ctx', type=int, help='context number (default: first seen)')
    parser.add_argument('--out', type=Path, help='output directory (default: <log stem>-moe)')
    args = parser.parse_args()
    try:
        windows = []
        latest = snapshots(args.log, args.ctx, windows)
        export(latest, windows, args.out or args.log.with_name(args.log.stem + '-moe'))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
