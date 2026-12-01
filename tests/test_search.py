import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

EXE, INSTANCE = map(lambda p: str(Path(p).resolve()), sys.argv[1:3])
sys.argv[1:] = []


class SearchTest(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [EXE, *map(str, args)], check=True, capture_output=True, text=True, timeout=15
        )

    def test_three_variants_are_feasible_and_reproducible(self):
        with tempfile.TemporaryDirectory() as d:
            for method in ('ga', 'multistart', 'ma'):
                outputs = []
                for rep in range(2):
                    sol = Path(d) / f'{method}-{rep}.sol'
                    log = sol.with_suffix('.csv')
                    self.run_cli('solve', INSTANCE, '--method', method, '--out', sol,
                                 '--steps', 30, '--seed', 17, '--log', log)
                    self.run_cli('validate', INSTANCE, sol)
                    with log.open(newline='') as f:
                        rows = list(csv.DictReader(f))
                    self.assertTrue(rows)
                    costs = [int(r['cost']) for r in rows]
                    times = [float(r['cpu_seconds']) for r in rows]
                    self.assertTrue(all(a > b for a, b in zip(costs, costs[1:])))
                    self.assertEqual(times, sorted(times))
                    self.assertEqual(costs[-1], int(sol.read_text().splitlines()[-1].split()[1]))
                    outputs.append((sol.read_bytes(), costs))
                self.assertEqual(*outputs)

    def test_ma_ls_prob_and_validation(self):
        with tempfile.TemporaryDirectory() as d:
            outputs = []
            for rep in range(2):
                sol = Path(d) / f'ma-prob-{rep}.sol'
                res = self.run_cli('solve', INSTANCE, '--method', 'ma', '--out', sol,
                                   '--steps', 40, '--seed', 17, '--ls-prob', '0.2', '--ls-cap', 0)
                self.run_cli('validate', INSTANCE, sol)
                self.assertIn('ls_runs=', res.stdout)
                outputs.append(sol.read_bytes())
            self.assertEqual(*outputs)

            bad_sol = Path(d) / 'bad.sol'
            for extra in (
                ['--method', 'ma', '--ls-prob', '1.5'],
                ['--method', 'ma', '--ls-prob', '-0.1'],
                ['--method', 'ga', '--ls-prob', '0.2'],
            ):
                proc = subprocess.run(
                    [EXE, 'solve', INSTANCE, '--out', str(bad_sol), *extra],
                    capture_output=True, text=True, timeout=15,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn('--ls-prob', proc.stderr)

    def test_crossover_and_mutation_options(self):
        with tempfile.TemporaryDirectory() as d:
            for crossover in ('ox', 'pmx', 'cx'):
                for mutation in ('swap', 'inversion', 'insertion'):
                    sol = Path(d) / f'{crossover}-{mutation}.sol'
                    self.run_cli(
                        'solve', INSTANCE, '--method', 'ga', '--out', sol,
                        '--steps', 25, '--seed', 17,
                        '--crossover', crossover, '--mutation', mutation,
                    )
                    self.run_cli('validate', INSTANCE, sol)

            bad_sol = Path(d) / 'bad.sol'
            for extra, err in (
                (['--method', 'ga', '--crossover', 'unknown'], '--crossover'),
                (['--method', 'ga', '--mutation', 'unknown'], '--mutation'),
                (['--method', 'multistart', '--crossover', 'pmx'], '--crossover'),
                (['--method', 'multistart', '--mutation', 'inversion'], '--mutation'),
            ):
                proc = subprocess.run(
                    [EXE, 'solve', INSTANCE, '--out', str(bad_sol), *extra],
                    capture_output=True, text=True, timeout=15,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(err, proc.stderr)


if __name__ == '__main__':
    unittest.main()
