import argparse
import ast
import importlib
import os
import time

from limlike.pipe import paths
from limlike.pipe.config import build_config
from limlike.pipe.datasets import datasets
from limlike.pipe.paths import stage_order

step_module = {
    'data': 'data', 'comps': 'comps', 'crossline': 'crossline', 'crossshot': 'crossshot',
    'ideal': 'templates_ideal', 'fiducials': 'fiducials', 'templates': 'templates_dd',
}

# the config keys that mark a stage's output as given
output_keys = {
    'data': ['data_vector_file', 'transfer_file'],
    'comps': ['comps_ens_file'],
    'crossline': ['crossline_ens_file'],
    'crossshot': ['crossshot_fid_file'],
    'ideal': ['ideal_ll_file', 'ideal_gal_file'],
    'fiducials': ['fiducials_file'],
    'templates': [],
}


def _produced_by(path, io):
    for stage, spec in io.items():
        if path in spec['outputs']:
            return stage
    return None


def _newest(files):
    return max((os.path.getmtime(p) for p in files if os.path.exists(p)), default=0.0)


def check_stage(stage, io):
    ok = True
    for p in io[stage]['inputs']:
        if not os.path.exists(p):
            producer = _produced_by(p, io)
            print(f'  MISSING input: {p}' + (f" (produced by stage '{producer}')" if producer else ''))
            ok = False
    newest_in = _newest(io[stage]['inputs'])
    for p in io[stage]['outputs']:
        if os.path.exists(p) and newest_in > os.path.getmtime(p):
            print(f'  STALE output (older than an input): {p}')
    return ok


def up_to_date(stage, io):
    outputs = io[stage]['outputs']
    return (all(os.path.exists(p) for p in outputs)
            and min(os.path.getmtime(p) for p in outputs) >= _newest(io[stage]['inputs']))


def run_stage(stage, cfg):
    given = [k for k in output_keys[stage] if cfg.get(k)]
    if given:
        raise RuntimeError(f"Stage '{stage}' outputs are given by {given}, so we won't "
                           f"overwrite them. Drop the override to rebuild this stage.")
    print(f"\n{'=' * 64}\n  STAGE {stage}  [{cfg['run_tag']}]\n{'=' * 64}")
    t0 = time.time()
    importlib.import_module(f'limlike.pipe.steps.{step_module[stage]}').run(cfg)
    print(f'[{stage}] done in {time.time() - t0:.1f} s')


def parse_set(items):
    out = {}
    for item in items or []:
        if '=' not in item:
            raise SystemExit(f'--set expects key=value, got: {item}')
        k, v = item.split('=', 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description='limlike.pipe: data-driven LIM template pipeline')
    ap.add_argument('--dataset', required=True, choices=sorted(datasets))
    ap.add_argument('--variant', default='cib', choices=['cib', 'nocib'])
    ap.add_argument('--stage', nargs='+', choices=stage_order,
                    help='stages to run, in dependency order whatever order you give')
    ap.add_argument('--all', action='store_true',
                    help='run every stage: ' + ' -> '.join(stage_order))
    ap.add_argument('--check', action='store_true',
                    help='print the stage graph and which artifacts exist, then exit')
    ap.add_argument('--skip-existing', action='store_true',
                    help='skip stages whose outputs exist and are newer than their inputs')
    ap.add_argument('--set', nargs='+', metavar='KEY=VALUE',
                    help='config overrides, e.g. --set ell_min=200 run_tag=test')
    args = ap.parse_args()

    cfg = build_config(args.dataset, args.variant, **parse_set(args.set))
    io = paths.stage_io(cfg)

    if args.check:
        print(f"Dataset {args.dataset} ({args.variant}) | run_tag={cfg['run_tag']} "
              f"| comps_tag={cfg['comps_tag']}")
        for stage, spec in io.items():
            print(f'\n[{stage}]')
            for p in spec['inputs']:
                print(f"  in : [{'ok ' if os.path.exists(p) else 'MISSING'}] {p}")
            for p in spec['outputs']:
                print(f"  out: [{'ok ' if os.path.exists(p) else 'absent '}] {p}")
        return

    if not (args.all or args.stage):
        ap.error('give --stage ... or --all (or --check)')
    if args.stage and 'crossshot' in args.stage and 'crossshot' not in io:
        ap.error(f'crossshot is off for {args.dataset}; --set crossshot=True to run it')
    stages = [s for s in io if args.all or s in args.stage]

    print(f'limlike.pipe | dataset={args.dataset} variant={args.variant}')
    print(f"run_tag   = {cfg['run_tag']}")
    print(f"comps_tag = {cfg['comps_tag']}")
    print(f"stages    = {' -> '.join(stages)}")

    t0 = time.time()
    for stage in stages:
        if not check_stage(stage, io):
            raise SystemExit(f"Stage '{stage}': missing inputs (see above). Run the stage "
                             f"that makes them or point its *_file key at an existing artifact.")
        if args.skip_existing and up_to_date(stage, io):
            print(f'[{stage}] outputs up to date, skipped')
            continue
        run_stage(stage, cfg)
    print(f'\nAll requested stages done in {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
