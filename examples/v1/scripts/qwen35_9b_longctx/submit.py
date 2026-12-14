#!/usr/bin/env python3
"""Build a stage-aware submission; only --execute freezes source and submits once."""
import argparse
import hashlib
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

WORKSPACE = '/mnt/shared-storage-gpfs2/plm-gpfs/kyyang'
STORAGE = '/mnt/shared-storage-user/linzhouhan/kyyang'
# Keep this repository's cluster settings independent of the formal training recipe.
ENDPOINT = 'https://h.pjlab.org.cn'
NAMESPACE = 'ailab-llmshare'
WORKER = 'examples/v1/scripts/qwen35_9b_longctx/worker.sh'
PROXIES = ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY')


def positive(value, name):
    number = int(value)
    if number <= 0:
        raise ValueError(f'{name} must be positive')
    return number


def storage_path(value, name):
    """Check server paths without resolving them against the dry-run host OS."""
    path = PurePosixPath(value)
    if not path.is_absolute() or '..' in path.parts or not path.is_relative_to(STORAGE) or str(path) == STORAGE:
        raise ValueError(f'{name} must be below {STORAGE}')
    return str(path)


def build(environ=None, repo=None):
    env = dict(os.environ if environ is None else environ)
    repo = Path(repo or env.get('CODE_DIR') or Path(__file__).resolve().parents[4])
    nodes = positive(env.get('NNODES', '4'), 'NNODES')
    user = re.sub('[^a-z0-9-]', '-', env.get('USER', 'user').lower()).strip('-')[:20] or 'user'
    default_id = f'{user}-q35h-{nodes * 8}g-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}'
    run_id = env.get('RUN_ID', default_id)
    if not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', run_id):
        raise ValueError('RUN_ID must be a Kubernetes-safe name of at most 63 characters')
    stages = env.get('NCP_STAGES', '1,2')
    if stages not in ('1', '2', '1,2'):
        raise ValueError('NCP_STAGES must be 1, 2, or 1,2')
    perf_only = env.get("PERF_ONLY", "0")
    if perf_only not in ("0", "1"):
        raise ValueError("PERF_ONLY must be 0 or 1")
    if perf_only == "1":
        if stages == "1,2":
            raise ValueError("PERF_ONLY requires one stage and explicit Stage2 initialization")
        if env.get("FORMAL_100B", "0").lower() in {"1", "true", "yes"}:
            raise ValueError("PERF_ONLY cannot be used for FORMAL_100B")
    if stages == '1,2' and any(env.get(key) for key in ('TOTAL_STEP', 'PHASE_STEPS')):
        raise ValueError('For two stages use STAGE1/2_STEPS and STAGE1/2_PHASE_STEPS, not TOTAL_STEP/PHASE_STEPS')
    if stages in ('1', '2'):
        for common, specific in (('TOTAL_STEP', f'STAGE{stages}_STEPS'), ('PHASE_STEPS', f'STAGE{stages}_PHASE_STEPS')):
            if env.get(common):
                if env.get(specific) and env[specific] != env[common]:
                    raise ValueError(f'{common} and {specific} disagree')
                env[specific] = env[common]
    run_dir = storage_path(env.get('RUN_DIR', env.get('RUNS_DIR', f'{STORAGE}/xtuner_runs/qwen35_9b_longctx') + '/' + run_id), 'RUN_DIR')
    output_root = storage_path(env.get('OUTPUT_ROOT', run_dir + '/outputs'), 'OUTPUT_ROOT')
    source = run_dir + '/source'
    if PurePosixPath(output_root).is_relative_to(source):
        raise ValueError('OUTPUT_ROOT cannot be inside the frozen source tree')
    # Prepacked inputs: Stage1 uses 64K packs, Stage2 uses 256K packs from this root.
    # STAGE1_DATA/STAGE2_DATA override paths; changing node count does not switch datasets.
    pack = f'{STORAGE}/longctx_40b/ncp_40b_two_stage_v1/data/packed'
    worker_env = {
        'DISTRIBUTED_JOB': 'true', 'RUN_ID': run_id, 'RUN_DIR': run_dir,
        'OUTPUT_ROOT': output_root, 'CODE_DIR': source, 'NNODES': str(nodes),
        'RUN_MASTER_PORT': env.get('RUN_MASTER_PORT', str(20000 + random.randrange(20000))),
        'FLA_SITE': env.get('FLA_SITE', f'{WORKSPACE}/qwen35_h_temp_sweep_20261027/.runtime-image-py312-fla051/site-packages'),
        # Stage1: pretrained step-475000 HF model weights, with fresh optimizer/LR states.
        # Paired Stage2 instead loads this run's completed Stage1 HF export in worker.sh.
        'INIT_CHECKPOINT': env.get('INIT_CHECKPOINT', f'{STORAGE}/hf_ckpts/ncp_qwen35_v3_step475k_traininit'),
        'STAGE1_DATA': env.get('STAGE1_DATA', pack + '/64k-s0-stage1-v1'),
        'STAGE2_DATA': env.get('STAGE2_DATA', pack + '/256k-s0-stage2-v1'),
        'NCP_STAGES': stages, 'STAGE1_STEPS': env.get('STAGE1_STEPS', '4768'),
        'STAGE2_STEPS': env.get('STAGE2_STEPS', '1414'),
        'MICRO_BATCH_SIZE': env.get('MICRO_BATCH_SIZE', '1'),
        'FORMAL_100B': env.get('FORMAL_100B', '0'),
        'SOURCE_MANIFEST': source + '/SOURCE_MANIFEST.json',
        'SOURCE_SHA256': '<set-after-source-freeze>',
    }
    optional = {
        'MASTER_ADDR', 'GLOBAL_BATCH_TOKENS', 'GLOBAL_BATCH_SIZE', 'SP_SIZE',
        'STAGE1_GLOBAL_BATCH_SIZE', 'STAGE2_GLOBAL_BATCH_SIZE',
        'STAGE1_MICRO_BATCH_SIZE', 'STAGE2_MICRO_BATCH_SIZE',
        'STAGE1_SP_SIZE', 'STAGE2_SP_SIZE', 'STAGE1_PHASE_STEPS', 'STAGE2_PHASE_STEPS',
        'STAGE1_CHECKPOINT_INTERVAL', 'STAGE2_CHECKPOINT_INTERVAL', 'CHECKPOINT_INTERVAL',
        'STAGE1_SHUFFLE', 'STAGE2_SHUFFLE',
        'START_STAGE2_FROM', 'DIRECT_STAGE2', 'HSDP_SHARDING_SIZE',
        'STAGE1_HSDP_SHARDING_SIZE', 'STAGE2_HSDP_SHARDING_SIZE',
        'OPTIMIZER', 'SWAP_OPTIMIZER', 'MUON_ENABLE_ALL2ALL', 'RESHARD_AFTER_FORWARD',
        'GRADIENT_ACCUMULATION_NO_SYNC',
        'STAGE1_RESHARD_AFTER_FORWARD', 'STAGE1_NO_SYNC', 'STAGE1_MUON_ENABLE_ALL2ALL',
        'STAGE2_RESHARD_AFTER_FORWARD', 'STAGE2_NO_SYNC', 'STAGE2_MUON_ENABLE_ALL2ALL',
        'MODEL_COMPILE', 'RECOMPUTE_RATIO', 'NO_SYNC', 'DATALOADER_WORKERS',
        'LOSS_CHUNK_SIZE', 'PROFILE_STEP', 'PROFILE_TIME', 'PROFILE_MEMORY',
        'PERF_ONLY', 'NCP_OPT_PROFILE', 'PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF',
        'TORCH_CUDA_ARCH_LIST', 'OMP_NUM_THREADS', 'FLA_CACHE_MODE',
    }
    optional.update(key for key in env if key.startswith(('NCCL_', 'TORCH_NCCL_', 'XTUNER_')))
    for key in sorted(optional):
        if key in env and env[key] != '':
            worker_env[key] = env[key]
    if nodes in (4, 16, 128) and 'GLOBAL_BATCH_TOKENS' not in worker_env:
        worker_env['GLOBAL_BATCH_TOKENS'] = str(nodes * 8 * 32768)
    for stage in (1, 2):
        horizon = positive(worker_env[f'STAGE{stage}_STEPS'], f'STAGE{stage}_STEPS')
        phase = positive(worker_env.get(f'STAGE{stage}_PHASE_STEPS', str(horizon)), f'STAGE{stage}_PHASE_STEPS')
        if phase > horizon:
            raise ValueError(f'STAGE{stage}_PHASE_STEPS cannot exceed STAGE{stage}_STEPS')
        if stages == '1,2' and stage == 1 and phase != horizon:
            raise ValueError('Paired Stage2 requires the completed Stage1 horizon; use NCP_STAGES=1 for a partial run')
    for stage_text in stages.split(','):
        stage = int(stage_text)
        sp_name = f'STAGE{stage}_SP_SIZE'
        sp = positive(worker_env.get(sp_name, worker_env.get('SP_SIZE', '8' if stage == 1 else '16')), sp_name)
        allowed_sp = (8, 16, 32) if stage == 1 else (16, 32)
        if sp not in allowed_sp or (nodes * 8) % sp:
            raise ValueError(f'Stage{stage} SP={sp} must be one of {allowed_sp} and divide WORLD_SIZE={nodes * 8}')
        worker_env[sp_name] = str(sp)
        sequence = 65536 if stage == 1 else 262144
        target = worker_env.get('GLOBAL_BATCH_TOKENS')
        if target:
            tokens = positive(target, 'GLOBAL_BATCH_TOKENS')
            if tokens % sequence:
                raise ValueError(f'GLOBAL_BATCH_TOKENS must be divisible by Stage{stage} sequence length {sequence}')
            default_gbs = str(tokens // sequence)
        else:
            default_gbs = '64'
        gbs_name = f'STAGE{stage}_GLOBAL_BATCH_SIZE'
        gbs = positive(worker_env.get(gbs_name, worker_env.get('GLOBAL_BATCH_SIZE', default_gbs)), gbs_name)
        if target and gbs * sequence != tokens:
            raise ValueError(f'{gbs_name}={gbs} does not match GLOBAL_BATCH_TOKENS={tokens}')
        if gbs % ((nodes * 8) // sp):
            raise ValueError(f'Stage{stage} GBS={gbs} must be divisible by DP={(nodes * 8) // sp}')
        worker_env[gbs_name] = str(gbs)
        mbs_name = f'STAGE{stage}_MICRO_BATCH_SIZE'
        raw_mbs = worker_env.get(mbs_name, worker_env['MICRO_BATCH_SIZE'])
        if not re.fullmatch(r'[1-9][0-9]*', str(raw_mbs)):
            raise ValueError(f'{mbs_name} must be a positive integer')
        mbs = int(raw_mbs)
        packs_per_dp = gbs // ((nodes * 8) // sp)
        if packs_per_dp % mbs:
            raise ValueError(f'{mbs_name}={mbs} must divide packs per DP replica (GBS / DP)={packs_per_dp}')
        worker_env[mbs_name] = str(mbs)
        if worker_env['FORMAL_100B'].lower() in {'1', 'true', 'yes'}:
            interval_name = f'STAGE{stage}_CHECKPOINT_INTERVAL'
            if int(worker_env.get(interval_name, worker_env.get('CHECKPOINT_INTERVAL', '5000'))) != 5000:
                raise ValueError(f'FORMAL_100B requires Stage{stage} checkpoint interval 5000')
    if worker_env.get('HSDP_SHARDING_SIZE'):
        shard = positive(worker_env['HSDP_SHARDING_SIZE'], 'HSDP_SHARDING_SIZE')
        if (nodes * 8) % shard:
            raise ValueError('HSDP_SHARDING_SIZE must divide WORLD_SIZE')
    # Match direct worker defaults and record the selected layout in the submission.
    if (nodes == 16 and '1' in stages.split(',')
            and not worker_env.get('STAGE1_HSDP_SHARDING_SIZE')
            and not worker_env.get('HSDP_SHARDING_SIZE')):
        worker_env['STAGE1_HSDP_SHARDING_SIZE'] = '64'
    for stage in stages.split(','):
        key = f'STAGE{stage}_HSDP_SHARDING_SIZE'
        value = worker_env.get(key)
        if value and value != 'full':
            shard = positive(value, key)
            if (nodes * 8) % shard:
                raise ValueError(f'{key} must divide WORLD_SIZE')
    if stages == '2' and not worker_env.get('START_STAGE2_FROM'):
        raise ValueError('Standalone Stage2 requires START_STAGE2_FROM=<completed Stage1 HF export>')
    if stages != '2' and worker_env.get('START_STAGE2_FROM'):
        raise ValueError('START_STAGE2_FROM is only for standalone Stage2; paired stages use their own Stage1 result')
    if worker_env.get('DIRECT_STAGE2', '0') == '1' and (stages != '2' or not worker_env.get('START_STAGE2_FROM')):
        raise ValueError('DIRECT_STAGE2=1 requires NCP_STAGES=2 and START_STAGE2_FROM')
    port = positive(worker_env['RUN_MASTER_PORT'], 'RUN_MASTER_PORT')
    if port > 65535:
        raise ValueError('RUN_MASTER_PORT must be in 1..65535')
    command = [
        # Pin the server name so pre-submit and post-submit lookups address this job.
        'rjob', 'submit', f'--name={run_id}', f'--metadata-name={run_id}',
        f'--namespace={NAMESPACE}', '--task-type=normal', '--priority=5',
        '--charged-group=llmshare_temp', '--private-machine=group',
        '--restart-policy=never', '--host-network=true', '--share-host-shm=True',
        '--custom-resources', 'rdma/mlnx_shared=8', 'mellanox.com/mlnx_rdma=1',
        '--gpu=8', '--cpu=96', '--memory=786432', '-P', str(nodes),
        '--image=registry.h.pjlab.org.cn/ailab-llmrazor/xtuner:pt29_20260904_76e7051',
        '--mount=gpfs://gpfs2/plm-gpfs:/mnt/shared-storage-gpfs2/plm-gpfs',
        '--mount=gpfs://gpfs1/linzhouhan:/mnt/shared-storage-user/linzhouhan',
    ]
    for key, value in worker_env.items():
        command += ['-e', f'{key}={value}']
    command += ['--', 'bash', source + '/' + WORKER]
    return {'argv': command, 'environment': worker_env, 'scheduler_entry': ENDPOINT,
            'source_repository': str(repo), 'gpus': nodes * 8, 'run_dir': run_dir}


def source_files(repo):
    repo = Path(repo).resolve()
    existing = repo / 'SOURCE_MANIFEST.json'
    if existing.exists():
        names = list(json.loads(existing.read_text(encoding='utf-8')))
    else:
        names = subprocess.check_output(
            ['git', '-C', str(repo), 'ls-files', '--cached', '--others', '--exclude-standard', '-z']
        ).decode('utf-8').split('\0')
    files = []
    for name in sorted(set(names) - {'', 'SOURCE_MANIFEST.json'}):
        path = repo / name
        if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts or '.git' in PurePosixPath(name).parts:
            raise ValueError(f'Invalid snapshot path: {name}')
        if not path.resolve().is_relative_to(repo):
            raise ValueError(f'External source symlink is unsupported: {name}')
        if path.is_file():
            files.append(name)
        elif existing.exists():
            raise ValueError(f'Frozen source file is missing: {name}')
    if WORKER not in files:
        raise ValueError(f'Source repository does not contain {WORKER}')
    return files


def write_json(path, value):
    Path(path).write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def freeze_source(repo, source):
    """Hash copied bytes, excluding Git metadata; this is stable across checkouts."""
    repo, source = Path(repo).resolve(), Path(source)
    names = source_files(repo)
    if source.resolve().is_relative_to(repo):
        raise ValueError('RUN_DIR/source must be outside the submitted repository')
    source.mkdir()
    manifest = {}
    for name in names:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / name, target)
        manifest[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    manifest_path = source / 'SOURCE_MANIFEST.json'
    write_json(manifest_path, manifest)
    return hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def validate_resume_source(output_root, digest):
    """Allow a new scheduler/log directory to reuse an existing native run."""
    root = Path(output_root)
    for work in root.glob('stage*/work_dir'):
        stamp = work / 'LONGCTX_RECIPE.json'
        if not stamp.exists():
            if any(work.iterdir()):
                raise ValueError(f'Refusing nonempty unstamped work directory: {work}')
            continue
        recipe = json.loads(stamp.read_text(encoding='utf-8'))
        if recipe.get('source_sha256') != digest:
            raise ValueError(f'Resume source differs from {stamp}; use the original frozen CODE_DIR')


def execute(spec):
    env = spec['environment']
    if not Path(env['FLA_SITE']).is_dir():
        raise ValueError('FLA_SITE does not exist')
    if '1' in env['NCP_STAGES'].split(',') and not (Path(env['INIT_CHECKPOINT']) / 'config.json').is_file():
        raise ValueError('INIT_CHECKPOINT must contain config.json')
    for stage in env['NCP_STAGES'].split(','):
        if not (Path(env[f'STAGE{stage}_DATA']) / 'manifest.json').is_file():
            raise ValueError(f'STAGE{stage}_DATA must contain manifest.json')
    if env.get('START_STAGE2_FROM') and not (Path(env['START_STAGE2_FROM']) / 'config.json').is_file():
        raise ValueError('START_STAGE2_FROM must contain config.json')
    run = Path(spec['run_dir'])
    # Unique attempt directory is deliberate; OUTPUT_ROOT may be reused for resume.
    run.mkdir(parents=True, exist_ok=False)
    digest = freeze_source(spec['source_repository'], run / 'source')
    validate_resume_source(env['OUTPUT_ROOT'], digest)
    env['SOURCE_SHA256'] = digest
    spec['argv'] = [arg.replace('SOURCE_SHA256=<set-after-source-freeze>', f'SOURCE_SHA256={digest}') for arg in spec['argv']]
    write_json(run / 'submission_command.json', spec)
    attempt = run / 'submission_attempt.json'
    job_name = env['RUN_ID']
    write_json(attempt, {'state': 'CHECKING_EXISTING_JOB', 'job_name': job_name})
    from brainpp.rjob.client import RJobClient
    from kubernetes.client.exceptions import ApiException
    for key in PROXIES:
        os.environ.pop(key, None)
    os.environ['KUBEBRAIN_CLUSTER_ENTRY'] = ENDPOINT
    client = RJobClient(
        cluster_entry=ENDPOINT, namespace=NAMESPACE,
        access_key=os.environ.get('BRAINPP_ACCESS_KEY_ID', ''),
        secret_key=os.environ.get('BRAINPP_SECRET_ACCESS_KEY', ''),
    )

    def get_job():
        return client.api.get_namespaced_custom_object('rjob.brainpp.cn', 'v1alpha1', NAMESPACE,
                                                       'rjobs', job_name, _request_timeout=20)

    try:
        get_job()
    except ApiException as exc:
        if exc.status != 404:
            raise
    else:
        raise RuntimeError('Job already exists; refusing duplicate submission')
    write_json(attempt, {'state': 'SUBMITTING_ONCE', 'job_name': job_name})
    shell = ('set -e\nsource /etc/profile.d/ssh-init.sh\n'
             f'unset {" ".join(PROXIES)}\n'
             f'export KUBEBRAIN_CLUSTER_ENTRY={shlex.quote(ENDPOINT)}\nexec "$@"')
    with (run / 'submission.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(['bash', '-lc', shell, 'submit-once', *spec['argv']], stdout=log, stderr=subprocess.STDOUT)
    try:
        server = get_job()
        state = 'CREATED_CONFIRMED_BY_GET'
        write_json(run / 'submitted.json', {'job_name': job_name, 'status': server.get('status', {})})
    except Exception:
        state = 'UNCONFIRMED_DO_NOT_RETRY'
    write_json(attempt, {'state': state, 'cli_returncode': result.returncode, 'job_name': job_name})
    if state != 'CREATED_CONFIRMED_BY_GET':
        raise RuntimeError('Creation is unconfirmed; query this exact job name before submitting again')
    print(state, job_name)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Defaults to preview; DRY_RUN=1 also forces preview when --execute is supplied.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Freeze source and submit the job")
    mode.add_argument("--dry-run", action="store_true", help="Print the submission plan without submitting")
    args = parser.parse_args()
    spec = build()
    if not args.execute or os.environ.get('DRY_RUN') == '1':
        print(json.dumps(spec, indent=2, ensure_ascii=False))
        return
    execute(spec)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        sys.exit(2)
