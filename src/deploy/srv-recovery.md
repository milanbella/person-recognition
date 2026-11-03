# Shop person-recognition recovery

Canonical root: `/srv/system-files/person-recognition`.
The four legacy paths are compatibility symlinks; keep them indefinitely for
old dataset YAML, recorded paths and virtualenv entry points.

## Migration backup

`recovery/backup-path.txt` identifies the stopped-state pre-migration archive.
It contains private configuration: keep the backup directory root-only.
The tar was compared against stopped source files before migration. Its SHA256
and a manifest of DB counts, model/calibration hashes and image hard links are
stored alongside it. This is a local rollback copy, not an off-site backup.

## Restoring a host

1. Install a compatible Ubuntu/Python/NVIDIA stack. Consult `host-inventory.json`,
   `dependencies/`, and `host-config/` for the captured baseline. Restore the
   `ovie` user (UID/GID 1000 on this host), or deliberately remap file ownership.
2. Restore the complete application tree and `/srv/system-files/shared/shop.env`,
   preserving owners, permissions, symlinks, hard links, ACLs and xattrs.
   Do not make secrets world-readable. Keep the machine disconnected from
   production backends until you are ready to authorize startup.
3. Inspect nginx and udev snapshots under `host-config/`; restore required host
   configuration deliberately, without overwriting unrelated/new host services.
   Install SSH/nginx prerequisites and reconnect Tailscale using its approved
   enrollment process. Do not clone a live machine's VPN identity.
4. Run `sudo python3 /srv/system-files/person-recognition/recovery/restore_srv.py`.
   It checks conflicting paths, restores compatibility aliases and registers
   systemd units. It does not start services, reinstall packages or change data.
5. Test the runtime interpreter and imports as `ovie`. Virtualenv copies may
   only work on the same compatible host/OS/Python. If rebuilding, preserve the
   old environment, create a new environment at the canonical path, then install
   the recorded package versions with the correct CUDA packages. Consult the
   repository's GPU installation instructions. Training uses its own environment.
   Dependency snapshots alone do not guarantee packages remain downloadable;
   offline recovery requires an independently tested wheel/package repository.
6. Validate SQLite integrity and old image/dataset paths. Verify expected ONNX
   providers, model hashes, calibration and six-camera mapping. A restored
   camera physically moved since calibration needs recalibration.
7. On the real production host, explicitly start live and poll
   `http://127.0.0.1:8002/cameras-status` until all six cameras are active. Then
   start training if wanted; check `/model-training/api/health` on port 8004.
   Inspect journals for restart loops; check old sessions and new capture/review.
8. If both services should start at boot, rerun the bootstrap with
   `--enable-services`. The retired drop-frames-test service must not be restored.

The shared environment file and systemd units contain credentials. Do not
commit or publish their contents. Backups include sensitive person photos.

## Future backups

For now, stop all recognition/training writers while taking a consistent backup.
Include SQLite WAL sidecars if present, capture originals, proxies, labels,
calibration, models, immutable datasets, training runs and service configuration.
Preserve hard links across the whole tree. Do not back up only the SQLite main
file while the app is writing it. Snapshot/online backup needs coordinated file
and DB handling, not just a database copy.

The actual recurring backup schedule, off-site retention and full bare-host
restore have NOT been verified by the migration. Verify those independently.

## Migration verification (2026-10-28)

Storage checks passed, including 18,580 historical image/metadata paths and
existing dataset directories. Training web APIs and old image downloads passed.
Live loaded the relocated models/calibrations but could not finish startup:
camera 2 disappeared from device enumeration. Both live and training web were
left stopped (training web was already stopped before migration). Checkout was
not restarted. Reconnect camera 2, start live, and complete six-camera/new-capture
checks. No reboot or bare-host restore drill has been performed.

Follow-up: all six cameras and both services started successfully after camera
2 was reconnected. No reboot or bare-host restore drill has yet been performed.

The separate YOLO training environment was repaired on 2026-10-28. The original
Python 3.12 packages were retained in a rebuilt `.venv` using private Python
3.12.16 under `training/python/`. Include that interpreter directory in backups.
Dependency checks, CUDA compute/NMS and checkpoint loading passed; no training
was performed. The old environment remains at
`training/.venv.before-python-repair-20261028T174544Z`. Details are in
`training/python-repair.json`; recovery dependency snapshots were refreshed.
The web service and live environments were not changed.

## Rollback

Current runtime update (2026-10-30): live/web and training use Python 3.14;
services, app, state and training use account `ovie`. Training `.venv` points to
`.venv-py314` (Python 3.14.4). Set YOLO_CONFIG_DIR to
`/srv/system-files/person-recognition/training/ultralytics-settings` for training.
Legacy home aliases remain; the bootstrap grants `ovie` traversal of
`/home/ovie1` through an ACL. Preserve ACLs in backups.
Consult `runtime-unification.json` and `before-unify-20261030T144423Z` for
the cutover manifest and unit/SQLite backups. The old 3.12 environments and
the 30 GB pre-migration archive are retained at the user's explicit request.
They are rollback artifacts, not active runtimes. Tiny isolated training,
CUDA NMS, ONNX export and live-detector inference passed under Python 3.14.
No full reboot/bare-host restoration has been tested.

Stop all writers. Verify each old path is the expected compatibility symlink
before removing that link only; move the current corresponding directory back
to its old location. Restore original unit contents from the pre-migration tar
to a staging directory, compare and reinstall; restore systemd links and reload.
Do not overwrite current state with the older backup after new writes occurred.
There is no automatic destructive rollback script.
