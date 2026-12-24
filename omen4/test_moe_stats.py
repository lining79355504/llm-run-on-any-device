"""Run with python -B omen4/test_moe_stats.py. Set BIN_DIR for the CPU integration test."""

import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from moe_stats import rank_fit, snapshots, summarize


def sample(snap, count, phase='prefill', ctx=1):
    rows = sum(count)
    return (f'MoE routes: ctx={ctx} snap={snap} phase={phase} tokens={rows} layers=1 experts={len(count)} full=1\n'
            f'MoE hot: ctx={ctx} snap={snap} phase={phase} layer=0 rows={rows} picks={rows} invalid=0\n'
            f'MoE counts: ctx={ctx} snap={snap} layer=0 counts={",".join(map(str, count))}\n')


class RouteStats(unittest.TestCase):
    def test_concentration(self):
        uniform = summarize([8] * 256)
        self.assertEqual((uniform['top8_pct'], uniform['n80'], uniform['effective_experts']), (3.125, 205, 256))
        self.assertEqual(rank_fit([12, 6, 4, 3]), (1.0, 1.0))
        self.assertEqual(rank_fit([7, 7, 7]), ('', ''))
        disjoint = summarize([0] * 8 + [3] * 8, [3] * 8 + [0] * 8)
        self.assertEqual((disjoint['shared_top8'], disjoint['prefill_top8_decode_pct']), (0, 0.0))

    def test_windows(self):
        first = [5] * 8 + [0] * 8
        last = [5] * 8 + [3] * 8
        text = sample(1, first) + sample(2, last) + sample(1, first, ctx=2) + sample(3, last, phase='decode')
        text += sample(4, [9] * 16)[:-4]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'routes.log'
            path.write_text(text.replace('counts=5,5', 'counts=5,\n5'), encoding='utf-16')
            windows = []
            with contextlib.redirect_stderr(io.StringIO()) as warnings:
                result = snapshots(path, windows=windows)
            self.assertIn('ignored 1', warnings.getvalue())
            self.assertEqual(result['prefill'][1][0], (64, last))
            self.assertEqual(result['decode'][0]['snap'], '3')
            self.assertEqual([w['picks'] for w in windows], [40, 24, 64])
            self.assertEqual((windows[1]['prev_top8_pct'], windows[1]['shared_prev_top8']), (0, 0))
            self.assertEqual(snapshots(path, 2)['prefill'][1][0], (40, first))
            path.write_text(sample(1, first).replace('invalid=0', 'invalid=1'))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(ValueError):
                snapshots(path)

    @unittest.skipUnless(os.getenv('BIN_DIR'), 'Set BIN_DIR to a build with test-llama-archs and llama-bench')
    def test_routing(self):
        bindir = Path(os.environ['BIN_DIR']).resolve()
        suffix = '.exe' if os.name == 'nt' else ''
        env = {k: v for k, v in os.environ.items() if not k.startswith(('LLAMA_', 'GGML_'))}
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([bindir / ('test-llama-archs' + suffix), '-a', 'qwen4exp', '-s', '123', '-o', tmp],
                           env=env, check=True, capture_output=True)
            path = Path(tmp) / 'bench.log'
            cmd = [bindir / ('llama-bench' + suffix), '-m', Path(tmp) / 'qwen4exp-moe.gguf', '-ngl', '0',
                   '-p', '0', '-d', '33', '-n', '3', '-b', '32', '-ub', '16', '-c', '256', '-r', '1', '-t', '2', '-v']
            for interval in ('0', '1'):
                env.update(LLAMA_MOE_STATS_EVERY=interval, LLAMA_MOE_STATS_FULL='1', LLAMA_MOE_STATS_TOP='1')
                with path.open('wb') as log:
                    subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL, stderr=log)
                if interval == '0':
                    self.assertNotIn(b'MoE routes:', path.read_bytes())
            stats = snapshots(path)
            self.assertEqual(stats['prefill'][1], {0: (33, [33, 33]), 1: (2, [2, 2])})
            self.assertEqual(stats['decode'][1], {0: (3, [3, 3]), 1: (3, [3, 3])})
            self.assertIn(b'top=0:33\n', path.read_bytes().replace(b'\r\n', b'\n'))


if __name__ == '__main__':
    unittest.main()
