"""Run the four correlation scripts sequentially using the active Python environment.

Usage:
    python run_correlations.py
    python run_correlations.py run --config correlation_config/template.json

Additional arguments are passed unchanged to each script. Stop on the first failure.
"""
from pathlib import Path
import subprocess
import sys


SCRIPTS = (
    'detailed_correlation_box_KL.py',
    'detailed_correlation_box_tiulpin.py',
    'detailed_correlation_box.py',
    'detailed_correlation_densenet.py',
)


def main():
    root = Path(__file__).resolve().parent
    for script in SCRIPTS:
        print(f'Running {script}', flush=True)
        result = subprocess.run(
            [sys.executable, str(root / script), *sys.argv[1:]],
            cwd=root,
        )
        if result.returncode:
            print(f'{script} failed (exit code {result.returncode}); stopping.', file=sys.stderr)
            return result.returncode
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
