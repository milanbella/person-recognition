"""Register restored /srv files without starting services or changing recognition data."""
import argparse
import os
from pathlib import Path
import pwd
import subprocess

ROOT = Path('/srv/system-files/person-recognition')
LINKS = {
    '/home/ovie1/person-recognition': ROOT / 'app',
    '/home/ovie1/person-recognition-training': ROOT / 'training',
    '/var/lib/person-recognition': ROOT / 'state',
    '/etc/person-recognition-live': ROOT / 'service-config',
}
SERVICES = ['person-recognition-live', 'person-recognition-model-training']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enable-services', action='store_true',
                        help='Enable live and training at boot, but do not start them.')
    args = parser.parse_args()
    if os.geteuid() != 0:
        raise SystemExit('Run as root.')
    user = pwd.getpwnam('ovie')
    if not Path('/srv/system-files/shared/shop.env').is_file():
        raise SystemExit('Restore the shared shop.env file first.')
    for service in SERVICES:
        if not (ROOT / 'service-config' / (service + '.service')).is_file():
            raise SystemExit('Missing restored unit: ' + service)
    links = dict(LINKS)
    links.update({f'/etc/systemd/system/{s}.service': ROOT / 'service-config' / (s + '.service')
                  for s in SERVICES})
    # Preflight every conflict before creating anything.
    for name, target in links.items():
        path = Path(name)
        if not target.exists():
            raise SystemExit('Missing restored target: ' + str(target))
        if path.exists() or path.is_symlink():
            if not path.is_symlink() or path.resolve() != target.resolve():
                raise SystemExit('Conflicting existing path; inspect manually: ' + name)
    for directory in ['app', 'state', 'training']:
        if (ROOT / directory).stat().st_uid != user.pw_uid:
            raise SystemExit('Restore ownership for ovie first: ' + directory)
    for name, target in links.items():
        path = Path(name)
        if not path.is_symlink():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(target, target_is_directory=target.is_dir())
    # Historical dataset paths and old console-script shebangs traverse this home.
    if subprocess.run(['runuser', '-u', 'ovie', '--', 'test', '-x', '/home/ovie1']).returncode:
        subprocess.run(['setfacl', '-m', 'u:ovie:--x', '/home/ovie1'], check=True)
    subprocess.run(['systemctl', 'daemon-reload'], check=True)
    if args.enable_services:
        subprocess.run(['systemctl', 'enable', *[s + '.service' for s in SERVICES[:2]]], check=True)
    print('Paths and units registered. No services started. Follow recovery/README.md for validation.')


if __name__ == '__main__':
    main()
