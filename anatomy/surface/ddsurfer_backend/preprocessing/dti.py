"""Execute DTI stages (pure-Python DTI estimation & SimpleITK registration/resampling) with per-output receipts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessing.cache import related_files, validate_output
from utils.stages import StageCache, subject_lock

ROOT = Path(__file__).resolve().parents[1]
SCALARS = ('FractionalAnisotropy', 'MinEigenvalue', 'MidEigenvalue', 'MaxEigenvalue', 'MeanDiffusivity')
TENSOR_SCALARS = SCALARS + ('Trace',)


def dti_estimator_script() -> Path:
    configured = os.environ.get('DSPACE_DTI_ESTIMATOR_SCRIPT')
    script = Path(configured).expanduser() if configured else ROOT.parents[2] / 'shared/dti_estimator.py'
    if not script.is_file():
        raise FileNotFoundError(f'DTI estimator script not found: {script}')
    return script


def itk_registration_script() -> Path:
    configured = os.environ.get('DSPACE_ITK_REGISTRATION_SCRIPT')
    script = Path(configured).expanduser() if configured else ROOT.parents[2] / 'shared/itk_registration.py'
    if not script.is_file():
        raise FileNotFoundError(f'ITK registration script not found: {script}')
    return script


def substitute(part, replacements):
    text = str(part)
    if text in replacements:
        return replacements[text]
    name, separator, value = text.partition('=')
    if separator and value in replacements:
        return f'{name}={replacements[value]}'
    return text


def run(args):
    folder = args.output_dir.resolve()
    stem = args.subject
    cache = StageCache(folder / '.stages.json', related_files, validate_output)
    helper_env = dict(os.environ)
    repo_root = str(ROOT.parents[2])
    existing_pp = helper_env.get('PYTHONPATH', '')
    if repo_root not in existing_pp.split(os.pathsep):
        helper_env['PYTHONPATH'] = f'{repo_root}{os.pathsep}{existing_pp}' if existing_pp else repo_root
    for name, value in (
        ('OMP_NUM_THREADS', '1'),
        ('OPENBLAS_NUM_THREADS', '1'),
        ('MKL_NUM_THREADS', '1'),
        ('NUMEXPR_NUM_THREADS', '1'),
        ('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', '1'),
        ('KMP_AFFINITY', 'disabled'),
        ('KMP_BLOCKTIME', '0'),
        ('OMP_WAIT_POLICY', 'PASSIVE'),
    ):
        helper_env.setdefault(name, value)

    def execute(key, command, inputs, outputs, link=None, tool=None):
        def action(staged):
            replacements = dict(zip(map(str, outputs), map(str, staged)))
            if link is not None:
                source_link = link.resolve()
                target_link = staged[0].parent / link.name
                try:
                    target_link.symlink_to(source_link)
                except OSError:
                    try:
                        os.link(source_link, target_link)
                    except OSError:
                        if source_link.is_dir():
                            shutil.copytree(source_link, target_link)
                        else:
                            shutil.copy2(source_link, target_link)
            actual = [substitute(part, replacements) for part in command]
            win_kwargs = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}
            subprocess.run(actual, check=True, env=helper_env, **win_kwargs)

        implementation = [Path(__file__), ROOT / 'preprocessing/cache.py', ROOT / 'utils/stages.py']
        if tool:
            implementation += tool
        elif len(command) > 1:
            implementation += [Path(command[1])]
        cache.run(key, list(inputs) + implementation, outputs, action, settings=list(map(str, command)))

    dwi_header = folder / f'{stem}.nhdr'
    mask_header = folder / f'{stem}-mask.nhdr'
    converter = ROOT / 'preprocessing/conversion/nhdr_write.py'
    execute(
        'dwi.header',
        [sys.executable, converter, '--nifti', args.dwi, '--bval', args.bval, '--bvec', args.bvec, '--nhdr', dwi_header],
        [args.dwi, args.bval, args.bvec, ROOT / 'preprocessing/conversion/bval_bvec_io.py'],
        [dwi_header],
        link=args.dwi,
    )
    execute(
        'mask.header',
        [sys.executable, converter, '--nifti', args.mask, '--nhdr', mask_header],
        [args.mask],
        [mask_header],
        link=args.mask,
    )

    tensor, b0 = (folder / f'{stem}-{kind}.nhdr' for kind in ('dti', 'b0'))
    scalars = SCALARS + (() if args.minimal else ('Trace',))
    scalar_outputs = [(kind, folder / f'{stem}-dti-{kind}.nhdr') for kind in TENSOR_SCALARS]
    dti_script = dti_estimator_script()
    execute(
        'tensor',
        [sys.executable, dti_script, 'estimate', '--enumeration', 'WLS']
        + [item for kind, path in scalar_outputs for item in ('--scalar', f'{kind}={path}')]
        + [dwi_header, tensor, b0],
        [dwi_header],
        [tensor, b0] + [path for _, path in scalar_outputs],
        tool=[dti_script],
    )

    reg_script = itk_registration_script()
    transform = folder / f'{stem}-b0ToAtlasT2.tfm'
    execute(
        'registration',
        [sys.executable, reg_script, 'register', '--fixed', args.reference_image, '--moving', b0, '--transform', transform],
        [b0, args.reference_image],
        [transform],
        tool=[reg_script],
    )

    def registered(kind):
        source = args.mask if kind == 'mask' else folder / f'{stem}-dti-{kind}.nhdr'
        output = folder / (f'{stem}-mask-Reg.nii.gz' if kind == 'mask' else f'{stem}-dti-{kind}-Reg.nii.gz')
        execute(
            f'resample.{kind}',
            [
                sys.executable,
                reg_script,
                'resample',
                '--input',
                source,
                '--reference',
                args.reference_image,
                '--transform',
                transform,
                '--output',
                output,
                '--interpolation',
                'nn' if kind == 'mask' else 'linear',
            ],
            [source, args.reference_image, transform],
            [output],
            tool=[reg_script],
        )

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(registered, scalars + ('mask',)))

    if not args.minimal:
        for kind in ('FractionalAnisotropy', 'Trace', 'MinEigenvalue', 'MidEigenvalue'):
            source = folder / f'{stem}-dti-{kind}-Reg.nii.gz'
            mask = folder / f'{stem}-mask-Reg.nii.gz'
            output = folder / f'{stem}-dti-{kind}-Reg-NormMasked.nii.gz'
            execute(
                f'normalize.{kind}',
                [
                    sys.executable,
                    ROOT / 'preprocessing/normalize_dti.py',
                    '--input',
                    source,
                    '--mask',
                    mask,
                    '--output',
                    output,
                    '--flip',
                    str(args.mask_flip),
                ],
                [source, mask],
                [output],
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject', required=True)
    for name in ('output-dir', 'dwi', 'bval', 'bvec', 'mask', 'reference-image'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--mask-flip', type=int, default=1)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--minimal', action='store_true')
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    with subject_lock(args.output_dir / '.dti.lock'):
        run(args)


if __name__ == '__main__':
    main()
