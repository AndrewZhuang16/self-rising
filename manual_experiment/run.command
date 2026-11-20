#!/bin/zsh
set -eu
cd "$(dirname "$0")/.."
exec .venv/bin/mjpython -m manual_experiment "$@"
