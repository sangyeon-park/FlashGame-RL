"""Expand finite true-start survival through successive vulnerable windows.

Each cycle starts from a pinned, previously verified q=360*k-85 entry.
The complete new 180000-action cycle is reverified before becoming a base.
Search failure stops with 'unresolved', never a universal extinction claim.
The optional cycle limit is a computation limit, not a survival conclusion.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from math import ceil, log10
from pathlib import Path

from certified_fast_tail import checked_source, certify, verify
from receding_certified_beam import extend


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)


def save_certificate(path, certificate):
    if path.exists():
        raise ValueError(f'checkpoint already exists: {path}')
    raw = json.dumps(certificate, indent=2).encode('utf-8')
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def run(source_path, source_sha256, output_directory, cycles=None, stop_file=None):
    source = checked_source(source_path, source_sha256)
    if (500+source['horizon'])%180000 != 137500:
        raise ValueError('source is not a vulnerable-window entry')
    output_directory.mkdir(parents=True, exist_ok=True)
    progress_path = output_directory/'progress.json'
    completed = 0
    progress = dict(status='running', updated_at=timestamp(), stage='initializing',
        last_verified_entry_path=str(source_path.resolve()),
        last_verified_entry_sha256=source_sha256,
        last_verified_entry_frame=source['horizon'], completed_cycles=0,
        universal_extinction_proven=False, infinite_survival_proven=False)
    while cycles is None or completed < cycles:
        if stop_file is not None and stop_file.exists():
            progress.update(status='stopped', updated_at=timestamp())
            write_json(progress_path, progress)
            return progress
        cycle_base = source
        cycle_base_path = str(source_path.resolve())
        cycle_base_hash = source_sha256
        center_frame = source['horizon']+42500
        center_q = (500+center_frame)//500
        exit_frame = center_frame+42500
        next_entry_frame = source['horizon']+180000
        cycle = dict(kind='certified_finite_survival_cycle_v1',
            started_at=timestamp(), center_q=center_q,
            base_path=cycle_base_path, base_sha256=cycle_base_hash,
            base_frame=cycle_base['horizon'], steps=[],
            universal_extinction_proven=False, infinite_survival_proven=False)
        manifest_path = output_directory/f'q{center_q}_cycle.json'
        if manifest_path.exists():
            raise ValueError(f'cycle manifest already exists: {manifest_path}')
        wide_precision = max(300,
            ceil(200*log10(3+(500+exit_frame)/150000))+70)
        narrow_precision = max(180,
            ceil(120*log10(3+(500+exit_frame)/150000))+50)
        bridge_precision = max(1500,
            ceil(1200*log10(3+(500+center_frame+900)/150000))+180)
        stages = [
            ('approach', center_frame-300, dict(adaptive=True,
                precision=narrow_precision)),
            ('center_bridge', center_frame+700, dict(lookahead=1200,
                commit=1000, width=1500, precision=bridge_precision,
                diversity_step=5)),
            ('postcenter', center_frame+6200, dict(lookahead=200,
                commit=100, width=256, precision=wide_precision)),
            ('exit', exit_frame, dict(adaptive=True,
                precision=narrow_precision)),
            ('easy_phase', next_entry_frame, None),
        ]
        for name, target, settings in stages:
            progress = dict(status='running', updated_at=timestamp(),
                center_q=center_q, stage=name, target_frame=target,
                last_verified_entry_path=cycle_base_path,
                last_verified_entry_sha256=cycle_base_hash,
                last_verified_entry_frame=cycle_base['horizon'],
                completed_cycles=completed,
                universal_extinction_proven=False,
                infinite_survival_proven=False)
            write_json(progress_path, progress)
            print(json.dumps(dict(event='stage_started', center_q=center_q,
                stage=name, target_frame=target)), flush=True)
            if settings is None:
                candidate, report = certify(source, target)
                reached_target = True
            else:
                candidate, report = extend(source, target,
                    preserve_lookahead=True, **settings)
                reached_target = report['reached_target']
            output_path = output_directory/f'q{center_q}_{name}.json'
            output_hash = save_certificate(output_path, candidate)
            cycle['steps'].append(dict(stage=name, path=str(output_path.resolve()),
                sha256=output_hash, horizon=candidate['horizon'], report=report))
            write_json(manifest_path, cycle)
            print(json.dumps(dict(event='stage_saved', stage=name,
                horizon=candidate['horizon'], sha256=output_hash)), flush=True)
            if not reached_target:
                partial_check = verify(cycle_base, candidate)
                cycle.update(status='unresolved', partial_verification=partial_check,
                    stopped_at=timestamp())
                write_json(manifest_path, cycle)
                progress.update(status='unresolved', updated_at=timestamp(),
                    partial_path=str(output_path.resolve()),
                    partial_sha256=output_hash, partial_frame=candidate['horizon'],
                    failure=report['failure'], partial_verification=partial_check)
                write_json(progress_path, progress)
                print(json.dumps(progress), flush=True)
                return progress
            source = candidate
            source_path, source_sha256 = output_path, output_hash
        progress.update(stage='whole_cycle_verification', target_frame=next_entry_frame,
                        updated_at=timestamp())
        write_json(progress_path, progress)
        print(json.dumps(dict(event='whole_cycle_verification_started',
            center_q=center_q, horizon=next_entry_frame)), flush=True)
        verified = verify(cycle_base, source)
        if not verified.get('ok'):
            cycle.update(status='verification_failed', verification=verified)
            write_json(manifest_path, cycle)
            progress.update(status='verification_failed', verification=verified,
                            updated_at=timestamp())
            write_json(progress_path, progress)
            raise ValueError(f'cycle verification failed: {verified}')
        completed += 1
        cycle.update(status='verified', verification=verified, completed_at=timestamp(),
            final_path=str(source_path.resolve()), final_sha256=source_sha256,
            final_frame=source['horizon'])
        write_json(manifest_path, cycle)
        progress.update(stage='cycle_completed', updated_at=timestamp(),
            last_verified_entry_path=str(source_path.resolve()),
            last_verified_entry_sha256=source_sha256,
            last_verified_entry_frame=source['horizon'], completed_cycles=completed)
        write_json(progress_path, progress)
        print(json.dumps(dict(event='cycle_verified', center_q=center_q,
            horizon=source['horizon'], sha256=source_sha256)), flush=True)
    progress.update(status='cycle_limit_reached', updated_at=timestamp())
    write_json(progress_path, progress)
    return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--base-sha256', required=True)
    parser.add_argument('--output-directory', type=Path, required=True)
    parser.add_argument('--cycles', type=int)
    parser.add_argument('--stop-file', type=Path,
                        help='finish the current verified cycle, then stop')
    args = parser.parse_args()
    if args.cycles is not None and args.cycles < 1:
        parser.error('--cycles must be positive')
    report = run(args.source, args.base_sha256, args.output_directory, args.cycles,
                 args.stop_file)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
