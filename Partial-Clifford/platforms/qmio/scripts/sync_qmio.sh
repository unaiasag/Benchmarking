#!/usr/bin/env bash
# Copy files between this computer and QMIO, to transpile locally (same
# versions as QMIO: conda environment with Python 3.11, Qiskit 2.2.3,
# numpy 1.26.4, qmiotools 0.2.1) and execute on QMIO.
#
# Usage, from Partial-Clifford (S = platforms/qmio/scripts):
#   $S/sync_qmio.sh calibrations [N]     # bring the latest N calibration files (default 1)
#   $S/sync_qmio.sh circuits <name> [<yml>]  # upload platforms/qmio/circuits/<name> (and the YAML) to QMIO
#   $S/sync_qmio.sh results [<folder>]   # bring platforms/qmio/results from QMIO (or one execution folder)
#   $S/sync_qmio.sh get-circuits <name>  # bring platforms/qmio/circuits/<name> from QMIO (if transpiled there)
#
# The folders are the same on both sides, relative to Partial-Clifford (here)
# and to QMIO_DIR (the Partial-Clifford folder on QMIO).
#
# Executed circuits and results are never overwritten: 'circuits' stops if
# platforms/qmio/circuits/<name> already exists on QMIO, 'get-circuits' and
# 'results <folder>' stop if the folder already exists here, and 'results'
# without a folder only adds the files that are missing here.
#
# After 'results', every execution folder with circuits_manifest.json and no
# circuits/ yet is archived: the local circuits (transpiled here) are checked
# against the SHA-256 recorded on QMIO and placed in <run>/circuits/ (hard
# links, no extra space), with SHA256SUMS, and the run folder becomes
# read-only. If the circuits are not here (transpiled on QMIO, or renamed):
#   $S/sync_qmio.sh get-circuits <name>   or
#   python3 -m core.circuit_archive platforms/qmio/results/<run> --circuits <folder>
#
# Each command opens a single SSH connection, so the password is asked once.
# The password is never stored: ssh asks for it. (To avoid typing it, set up
# an SSH key with 'ssh-copy-id', if CESGA allows it.)

# ---- Access data ------------------------------------------------------------
# Write them in platforms/qmio/scripts/qmio_access.local (ignored by git, so they are never
# published), for example:
#   QMIO_USER="myuser"
#   QMIO_HOST="qmio.cesga.es"
ACCESS_FILE="$(dirname "$0")/qmio_access.local"
[[ -f "$ACCESS_FILE" ]] && source "$ACCESS_FILE"
QMIO_USER="${QMIO_USER:-<usuario>}"
QMIO_HOST="${QMIO_HOST:-<host-qmio>}"
# Folder Partial-Clifford on QMIO (relative to the home folder there)
QMIO_DIR="${QMIO_DIR:-pcrb/Partial-Clifford}"
# ---------------------------------------------------------------------------

# Data folders, relative to Partial-Clifford (the same on QMIO)
CIRCUITS_DIR="platforms/qmio/circuits"
RESULTS_DIR="platforms/qmio/results"

REMOTE_CALIBRATIONS="${QMIO_REMOTE_CALIBRATIONS:-/opt/cesga/qmio/hpc/calibrations}"
LOCAL_CALIBRATIONS="${QMIO_CALIBRATIONS:-$HOME/qmio_calibrations}"

set -euo pipefail

if [[ "$QMIO_USER" == "<usuario>" || "$QMIO_HOST" == "<host-qmio>" ]]; then
    echo "Write QMIO_USER and QMIO_HOST in $ACCESS_FILE (see the top of $0)." >&2
    exit 1
fi
REMOTE="$QMIO_USER@$QMIO_HOST"

case "${1:-}" in
    calibrations)
        n="${2:-1}"
        mkdir -p "$LOCAL_CALIBRATIONS"
        echo "Bringing the latest $n calibration file(s) from $REMOTE:$REMOTE_CALIBRATIONS"
        ssh "$REMOTE" "cd $REMOTE_CALIBRATIONS && ls -1 ????_??_??__??_??_??.json | sort | tail -n $n | tar cf - -T -" \
            | tar xvf - -C "$LOCAL_CALIBRATIONS"
        echo "Calibrations in $LOCAL_CALIBRATIONS (latest: $(ls -1 "$LOCAL_CALIBRATIONS" | sort | tail -n 1))"
        ;;
    circuits)
        name="${2:?give the experiment name (folder in $CIRCUITS_DIR)}"
        [[ -d "$CIRCUITS_DIR/$name" ]] || { echo "$CIRCUITS_DIR/$name does not exist" >&2; exit 1; }
        files=("$CIRCUITS_DIR/$name")
        if [[ -n "${3:-}" ]]; then
            [[ -f "$3" ]] || { echo "$3 does not exist" >&2; exit 1; }
            files+=("$3")
        fi
        echo "Uploading ${files[*]} to $REMOTE:$QMIO_DIR/"
        # The check runs on QMIO in the same connection; if the folder exists
        # nothing is extracted (and the local tar stops with a broken pipe)
        tar cf - "${files[@]}" \
            | ssh "$REMOTE" "if [ -e $QMIO_DIR/$CIRCUITS_DIR/$name ]; then
                                 echo '$CIRCUITS_DIR/$name already exists on QMIO: nothing uploaded (rename it there, or upload with another experiment name)' >&2
                                 exit 3
                             fi
                             mkdir -p $QMIO_DIR/$CIRCUITS_DIR $QMIO_DIR/$RESULTS_DIR && tar xvf - -C $QMIO_DIR" \
            || { echo "Upload stopped: nothing was overwritten." >&2; exit 1; }
        ;;
    get-circuits)
        # Bring back circuits transpiled on QMIO (config.json + depth_*.pk)
        name="${2:?give the experiment name (folder in $CIRCUITS_DIR on QMIO)}"
        if [[ -e "$CIRCUITS_DIR/$name" ]]; then
            echo "$CIRCUITS_DIR/$name already exists here: nothing brought (rename it first)" >&2
            exit 1
        fi
        mkdir -p $CIRCUITS_DIR
        echo "Bringing $REMOTE:$QMIO_DIR/$CIRCUITS_DIR/$name"
        ssh "$REMOTE" "cd $QMIO_DIR && tar cf - $CIRCUITS_DIR/$name" | tar xvf - -C .
        ;;
    results)
        # Each execution is in its own folder $RESULTS_DIR/<experiment>_<date>/;
        # the structure is kept, so every execution stays in its folder here too
        mkdir -p $RESULTS_DIR
        what="$RESULTS_DIR${2:+/$2}"
        if [[ -n "${2:-}" && -e "$what" ]]; then
            echo "$what already exists here: nothing brought (rename it first)" >&2
            exit 1
        fi
        echo "Bringing $REMOTE:$QMIO_DIR/$what (files that already exist here are kept, not overwritten)"
        ssh "$REMOTE" "cd $QMIO_DIR && tar cf - $what" | tar xvf - -C . --skip-old-files
        # Archive the executed circuits of the runs that are not archived yet
        for manifest in $RESULTS_DIR/*/circuits_manifest.json; do
            [[ -f "$manifest" ]] || continue
            run="$(dirname "$manifest")"
            [[ -e "$run/circuits" ]] && continue
            python3 -m core.circuit_archive "$run" --circuits-root "$CIRCUITS_DIR" \
                || echo "  -> $run: archive it later (see the top of $0)" >&2
        done
        ;;
    *)
        sed -n '2,30p' "$0"
        exit 1
        ;;
esac
