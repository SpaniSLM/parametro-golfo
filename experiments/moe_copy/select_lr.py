"""Select a fixed learning rate by the internal validation result, not the exam."""

import argparse
import json
import math
from pathlib import Path


CANDIDATES = ('0.006', '0.012', '0.020')


def final_window(path, final_step):
    # A reboot can leave an invalid historical JSONL record. Only the complete
    # terminal training window is relevant, and it must be present.
    for line in reversed(path.read_bytes().splitlines()):
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(row, dict) and row.get('step') == final_step and 'unused_experts' in row:
            return row
    raise ValueError(f'{path}: missing the final expert-load window at step {final_step}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    out = parser.parse_args().output
    results = {}
    eligible = {}
    shared_config = None
    for tag in CANDIDATES:
        folder = out / 'calibration' / tag
        path = folder / 'summary.json'
        if not path.is_file():
            results[tag] = {'status': 'incomplete'}
            continue
        result = json.loads(path.read_text())
        config = result['config']
        protocol = (config['arm'], config['batch'], config['steps'], config['matrix_lr'], config['optimizer'])
        if protocol != ('D', 96, 520, float(tag), 'original-normuon') or result['tokens'] != 49_920_000:
            raise ValueError(f'Unexpected calibration protocol for learning rate {tag}')
        run_config = {key: value for key, value in config.items() if key != 'matrix_lr'}
        if shared_config is None:
            shared_config = run_config
        elif run_config != shared_config:
            raise ValueError(f'Calibration configurations differ beyond learning rate: {tag}')
        score = result['validation']['approximate_weighted_bpb']
        final = final_window(folder / 'metrics.jsonl', config['steps'])
        stable = math.isfinite(score) and score > 0 and final['unused_experts'] == 0
        results[tag] = dict(status='eligible' if stable else 'ineligible',
                            approximate_weighted_bpb=score, final_window_unused_experts=final['unused_experts'])
        if stable:
            eligible[tag] = score
    if not eligible:
        raise ValueError('No complete calibration with finite validation and active experts')
    winner = min(eligible, key=eligible.__getitem__)
    decision = dict(matrix_lr=winner, criterion='Lowest internal BPB; no unused expert in the final window', candidates=results)
    path = out / 'selection.json'
    if path.exists() and json.loads(path.read_text()) != decision:
        raise ValueError('A previous selection differs; do not overwrite a full run')
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(decision, indent=2) + '\n')
    tmp.replace(path)
    print(winner)


if __name__ == '__main__':
    main()
