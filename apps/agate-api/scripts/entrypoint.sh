#!/bin/sh
set -e
export PYTHONPATH="/app/apps/agate-api/src:${PYTHONPATH:-}"
cd /app/apps/agate-api
# Exit before uvicorn --reload when secrets are missing or public outside development mode;
# the reloader would otherwise keep the container up with no server.
python -m backfield_auth.deployment_secrets agate-api
if [ "${BACKFIELD_LOCAL_BOOTSTRAP:-0}" = "1" ]; then
  python -m api.local_bootstrap
fi
exec uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
