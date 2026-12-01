#!/bin/sh
set -e

arq app.worker.WorkerSettings &
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
