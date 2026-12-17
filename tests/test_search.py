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

    def test_week11_options_and_milestones(self):
        with tempfile.TemporaryDirectory() as d:
            outputs = []
            for rep in range(2):
                sol = Path(d) / f'ma-ext-{rep}.sol'
                self.run_cli(
                    'solve', INSTANCE, '--method', 'ma', '--out', sol,
                    '--steps', 30, '--seed', 19, '--ls-prob', '0.5', '--ls-cap', 0,
                    '--ls-mode', 'extended', '--diversity', 'biased',
                    '--init-ls', 1, '--restart-patience', 10,
                )
                self.run_cli('validate', INSTANCE, sol)
                outputs.append(sol.read_bytes())
            self.assertEqual(*outputs)

            dedup_sol = Path(d) / 'ma-dedup.sol'
            self.run_cli(
                'solve', INSTANCE, '--method', 'ma', '--out', dedup_sol,
                '--steps', 30, '--seed', 19, '--ls-prob', '0.5', '--ls-cap', 0,
                '--ls-mode', 'extended', '--diversity', 'dedup',
            )
            self.run_cli('validate', INSTANCE, dedup_sol)

            # Test multistart with extended LS and milestones under CPU budget.
            ms_sol = Path(d) / 'ms.sol'
            ms_prefix = Path(d) / 'snap'
            self.run_cli(
                'solve', INSTANCE, '--method', 'multistart', '--out', ms_sol,
                '--cpu-seconds', '0.15', '--seed', 7, '--ls-cap', 0,
                '--ls-mode', 'extended', '--milestones', '0.05,0.1',
                '--milestone-prefix', ms_prefix,
            )
            self.run_cli('validate', INSTANCE, ms_sol)

            summary_csv = Path(f'{ms_prefix}_milestones.csv')
            self.assertTrue(summary_csv.exists())
            with summary_csv.open(newline='') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r['milestone_seconds'] for r in rows], ['0.05', '0.1'])
            reached_costs = []
            for row in rows:
                if row['reached'] == '1':
                    m_val = float(row['milestone_seconds'])
                    self.assertLessEqual(float(row['cpu_seconds']), m_val)
                    m_sol = Path(row['sol_path'])
                    self.assertTrue(m_sol.exists())
                    self.run_cli('validate', INSTANCE, m_sol)
                    reached_costs.append(int(row['cost']))
            self.assertTrue(reached_costs)
            self.assertTrue(all(a >= b for a, b in zip(reached_costs, reached_costs[1:])))

            bad_sol = Path(d) / 'bad.sol'
            for extra, err in (
                (['--method', 'ga', '--ls-mode', 'extended'], '--ls-mode'),
                (['--method', 'multistart', '--diversity', 'biased'], '--diversity'),
                (['--method', 'multistart', '--init-ls', '1'], '--init-ls'),
                (['--method', 'multistart', '--restart-patience', '5'], '--restart-patience'),
                (['--method', 'ma', '--milestones', '1,2'], '--milestones'),
                (['--method', 'ma', '--cpu-seconds', '1.0', '--milestones', '0.5,1.5',
                  '--milestone-prefix', str(Path(d) / 'x')], '--milestones'),
                (['--method', 'ma', '--milestones', '2,1',
                  '--milestone-prefix', str(Path(d) / 'y')], '--milestones'),
            ):
                proc = subprocess.run(
                    [EXE, 'solve', INSTANCE, '--out', str(bad_sol), *extra],
                    capture_output=True, text=True, timeout=15,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(err, proc.stderr)

    def test_week12_swapstar_and_infeasible_options(self):
        with tempfile.TemporaryDirectory() as d:
            for div in ('none', 'dedup', 'biased'):
                outputs = []
                for rep in range(2):
                    sol = Path(d) / f'ma-w12-{div}-{rep}.sol'
                    self.run_cli(
                        'solve', INSTANCE, '--method', 'ma', '--out', sol,
                        '--steps', 30, '--seed', 23, '--ls-prob', '0.5', '--ls-cap', 0,
                        '--ls-mode', 'swapstar', '--diversity', div,
                        '--infeasible', 1, '--repair-prob', '0.5', '--target-feasible', '0.2',
                    )
                    self.run_cli('validate', INSTANCE, sol)
                    outputs.append(sol.read_bytes())
                self.assertEqual(*outputs)

            ms_sol = Path(d) / 'ms-ss.sol'
            self.run_cli(
                'solve', INSTANCE, '--method', 'multistart', '--out', ms_sol,
                '--steps', 10, '--seed', 7, '--ls-cap', 0, '--ls-mode', 'swapstar',
            )
            self.run_cli('validate', INSTANCE, ms_sol)

            bad_sol = Path(d) / 'bad.sol'
            for extra, err in (
                (['--method', 'multistart', '--infeasible', '1'], '--infeasible'),
                (['--method', 'ga', '--repair-prob', '0.5'], '--repair-prob'),
                (['--method', 'ma', '--infeasible', '2'], '--infeasible'),
                (['--method', 'ma', '--repair-prob', '1.2'], '--repair-prob'),
                (['--method', 'ma', '--target-feasible', '0'], '--target-feasible'),
                (['--method', 'ma', '--target-feasible', '1'], '--target-feasible'),
            ):
                proc = subprocess.run(
                    [EXE, 'solve', INSTANCE, '--out', str(bad_sol), *extra],
                    capture_output=True, text=True, timeout=15,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(err, proc.stderr)


if __name__ == '__main__':
    unittest.main()
