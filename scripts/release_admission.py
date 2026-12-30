"""Operator-only, non-mutating inspection of the pinned pre-W4 baseline. Never approves deployment."""
import argparse
import http.client
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

BASE = '68600ebe5e3d94513ccb59699a9367cc500be649'
RUNTIME = Path('/4TNVMe3/xiaoshu-companion-runtime')
UNIT = 'xiaoshu-companion.service'
# Fixed loopback only. Never follow redirects, consult proxy variables or attach credentials.
CHECKS = {'ab': (7878, '/healthz'), 'ha_tunnel': (18123, '/healthz'),
          'asr': (18084, '/health'), 'local_model': (18082, '/health')}


def units(name, fields):
    result = subprocess.run(['systemctl', '--user', 'show', name, *['-p' + field for field in fields]],
                            text=True, capture_output=True, check=True, timeout=5)
    return dict(line.split('=', 1) for line in result.stdout.splitlines())


def service():
    data = units(UNIT, ['MainPID', 'ActiveState', 'WorkingDirectory', 'InvocationID', 'NRestarts'])
    pid = int(data['MainPID'])
    if (data['ActiveState'] != 'active' or pid <= 1 or not data['InvocationID']
            or data['WorkingDirectory'] != str(RUNTIME / 'releases' / BASE)):
        raise ValueError('not the expected baseline')
    proc = Path('/proc') / str(pid)
    if proc.stat().st_uid != os.geteuid() or not (proc / 'cwd').samefile(data['WorkingDirectory']):
        raise ValueError('unexpected process')
    return data, proc


def health(name):
    port, route = CHECKS[name]
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
    try:
        conn.request('GET', route)
        status = conn.getresponse().status
        if name == 'ha_tunnel':
            return 'authentication_required' if status == 401 else 'unexpected_status'
        return 'http_ok' if status == 200 else 'unexpected_status'
    except (OSError, http.client.HTTPException):
        return 'unavailable'
    finally:
        conn.close()


def inventory(env, home):
    """Resolve paths only inside the inspector. Defaults match the pinned service release."""
    runtime = Path(env.get('XIAOSHU_RUNTIME_DIR', RUNTIME))
    freehand = Path(env.get('FREEHAND_HOME') or home / '.freehand')
    return {
        'household': ('rw_db', env.get('XIAOSHU_HOUSEHOLD_DB', runtime / 'household.db')),
        'ab_family': ('rw_db', env.get('XIAOSHU_AB_DB') or home / '.agent-bridge-secure/data/agent-bridge/family/state.db'),
        'ab_sessions': ('broker', env.get('AGENT_BRIDGE_DB', home / '.local/share/agent-bridge/state.db')),
        'ab_presence': ('project_only', env.get('XIAOSHU_PRESENCE_DB')),
        'node_registry': ('private_ro', env.get('XIAOSHU_NODE_REGISTRY')),
        'media_registry': ('private_ro', env.get('XIAOSHU_MEDIA_REGISTRY')),
        'freehand_history': ('broker_dir', freehand / 'sessions'),
        'freehand_submit': ('broker', freehand / 'web.json'),
        'ha_client': ('private_ro', home / '.xiaoshu-ha/client.key'),
        'ha_mapping': ('private_ro', env.get('XIAOSHU_HA_READ_CONFIG')),
        'tls_cert': ('asset_ro', env.get('XIAOSHU_SSL_CERT', RUNTIME / 'certs/lan.crt')),
        'tls_key': ('private_ro', env.get('XIAOSHU_SSL_KEY', RUNTIME / 'certs/lan.key')),
        'asr_fallback': ('asset_ro', env.get('XIAOSHU_SENSEVOICE_MODEL', RUNTIME / 'models/sensevoice/model.int8.onnx')),
        'asr_tokens': ('asset_ro', env.get('XIAOSHU_SENSEVOICE_TOKENS', RUNTIME / 'models/sensevoice/tokens.txt')),
        'speaker': ('asset_ro', env.get('XIAOSHU_SPEAKER_MODEL', RUNTIME / 'models/speaker/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx')),
        'tts_model': ('asset_ro', env.get('XIAOSHU_KOKORO_MODEL', home / '.local/share/ab-tts/kokoro-v1.0.onnx')),
        'tts_voices': ('asset_ro', env.get('XIAOSHU_KOKORO_VOICES', home / '.local/share/ab-tts/voices-v1.0.bin')),
        'tts_vocab': ('asset_ro', env.get('XIAOSHU_KOKORO_VOCAB_SRC', '/Data/CascadeProjects/agent-bridge/crates/ab-tts/src/kokoro.rs')),
    }


def metadata(role, raw, *, discovery=False):
    if not raw:
        return 'not_configured'
    path = Path(raw)
    if not path.is_absolute() or '..' in path.parts:
        return 'invalid_path'
    try:
        if discovery:
            # web.json carries a server-wide bearer. Inspect only its immediate home and inode.
            parent = path.parent.lstat()
            if stat.S_ISLNK(parent.st_mode):
                return 'review_link'
            if not stat.S_ISDIR(parent.st_mode):
                return 'invalid_type'
            if parent.st_uid != os.geteuid() or stat.S_IMODE(parent.st_mode) != 0o700:
                return 'review_permissions'
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            return 'review_link'
        if role == 'broker_dir':
            return 'directory' if stat.S_ISDIR(info.st_mode) else 'invalid_type'
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            return 'invalid_file'
        if discovery or role in ('private_ro', 'rw_db'):
            if info.st_uid != os.geteuid() or info.st_mode & 0o077 or info.st_nlink != 1:
                return 'review_permissions'
            if discovery and stat.S_IMODE(info.st_mode) != 0o600:
                return 'review_permissions'
        if not os.access(path, os.R_OK):
            return 'not_readable'
        if role == 'rw_db' and not (os.access(path, os.W_OK) and os.access(path.parent, os.W_OK | os.X_OK)):
            return 'check_wal_access'
        return 'present'
    except FileNotFoundError:
        return 'missing'
    except (OSError, ValueError):
        return 'inaccessible'


def assess(env, home, shared, tunnel, checks):
    files = {name: {'role': role, 'metadata': metadata(role, raw, discovery=(name == 'freehand_submit'))}
             for name, (role, raw) in inventory(env, home).items()}
    blockers = []
    if shared:
        blockers.append('shared_mount_namespace')
    if 'SSH_AUTH_SOCK' in env:
        blockers.append('inherited_ssh_agent')
    if env.get('XIAOSHU_ROUTER_SSH'):
        blockers.append('direct_router_ssh')
    if env.get('XIAOSHU_ROUTER_REBOOT') == '1':
        blockers.append('must_preserve_confirmed_reboot')
    if env.get('XIAOSHU_FREEHAND_SEND') == '1':
        blockers.append('must_preserve_freehand_submit')
    if 'XIAOSHU_PRESENCE_DB' in env:
        blockers.append('replace_direct_presence_database')
    for name, record in files.items():
        if record['metadata'] not in ('present', 'directory'):
            if name == 'ha_mapping' and record['metadata'] == 'not_configured':
                continue  # availability of the tunnel never grants entity access
            blockers.append('review_' + name)
    if not tunnel:
        blockers.append('ha_tunnel_not_active')
    for name, result in checks.items():
        if result != ('authentication_required' if name == 'ha_tunnel' else 'http_ok'):
            blockers.append('review_' + name + '_endpoint')
    # Host-side evidence cannot attest to the candidate sandbox, consent or production data safety.
    return {'schema': 'xiaoshu.admission.v1', 'baseline': BASE[:10], 'decision': 'HOLD',
            'inventory': files, 'tunnel_active': tunnel, 'anonymous_loopback': checks,
            'incompatibilities': blockers,
            'unverified': ['isolated_candidate_mounts_and_connections', 'task_and_freehand_brokers',
                           'router_identity_and_trusted_confirmation', 'ha_authenticated_scope',
                           'speech_broadcast_privacy', 'tls_and_mobile', 'coordinated_backup_and_rollback',
                           'operator_release_approval']}


def inspect(loopback):
    before, proc = service()
    shared = (proc / 'ns/mnt').samefile('/proc/self/ns/mnt')
    if not shared or not (proc / 'root').samefile('/'):
        raise ValueError('host metadata cannot represent this service')
    env = {}
    for entry in (proc / 'environ').read_bytes().split(b'\0'):
        key, _, value = entry.partition(b'=')
        if key in (b'SSH_AUTH_SOCK', b'XIAOSHU_ROUTER_SSH'):
            env[os.fsdecode(key)] = 'configured' if value else ''
        elif key.startswith(b'XIAOSHU_') or key in (b'HOME', b'AGENT_BRIDGE_DB', b'FREEHAND_HOME'):
            env[os.fsdecode(key)] = os.fsdecode(value)
    home = Path(env['HOME'])
    if home != Path.home():
        raise ValueError('unexpected home')
    tunnel = units('xiaoshu-ha-tunnel.service', ['ActiveState'])['ActiveState'] == 'active'
    checks = {}
    if loopback:
        overrides = {'ab': ('XIAOSHU_AB_HTTP_URL',), 'ha_tunnel': (),
                     'asr': ('XIAOSHU_QWEN3_ASR_HEALTH_URL', 'XIAOSHU_ASR_BACKEND'),
                     'local_model': ('XIAOSHU_LOCAL_QWEN4_URL', 'XIAOSHU_FAST_2B_ENABLED')}
        for name, keys in overrides.items():
            checks[name] = 'custom_configuration' if any(k in env for k in keys) else health(name)
    report = assess(env, home, shared, tunnel, checks)
    if service()[0] != before:
        raise ValueError('service changed')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--loopback', action='store_true', help='anonymous GET on four fixed local health routes')
    args = parser.parse_args()
    try:
        report = inspect(args.loopback)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError):
        print(json.dumps({'decision': 'HOLD', 'error': 'baseline_not_verifiable'}))
        return 1
    print(json.dumps(report, sort_keys=True))
    return 2


if __name__ == '__main__':
    sys.exit(main())
