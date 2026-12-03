set -e

LOCAL_DIR="/c/wi/luxonis/person-recognition/"
REMOTE_USER="root"
REMOTE_HOST="ovie"
if [[ $# == 1 && $1 == --tailscale ]]; then
    REMOTE_HOST="ovie_tailscale"
elif [[ $# != 0 ]]; then
    echo "Usage: ./sync.sh [--tailscale]" >&2
    exit 2
fi
REMOTE_DIR="/srv/system-files/person-recognition/app/"

rsync -avz --delete \
    -e 'ssh -o BatchMode=yes -o IdentitiesOnly=yes -o HostKeyAlias=ovie -o StrictHostKeyChecking=yes -i /c/wi/luxonis/ssh_root_ovie/ssh_root_ovie' \
    --chown=ovie:ovie \
    --exclude='models/' \
    --exclude='.git/' \
    --exclude='.gitignore' \
    --exclude='src/.venv' \
    --exclude='src/.cache' \
    --exclude='src/.depthai_cached_models/' \
    --exclude='src/recordings/' \
    --exclude='src/state/' \
    --exclude='src/live_runs/' \
    --exclude='src/test-runs/' \
    --exclude='src/plane_calibrations/' \
    --exclude='src/shelf_calibrations/' \
    --exclude='src/evidence/' \
    --exclude='src/embedding_runs/' \
    --exclude='src/identity_runs/' \
    --exclude='src/entry_session_runs/' \
    "$LOCAL_DIR" \
    "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_DIR}"

echo "Sync completed."
