#!/usr/bin/env bash
# Stage 1, shared by every method: data collection, the image autoencoder and
# feature extraction for one task and seed. Writes a completion marker for the
# mode (full or debug) only after all three steps succeed.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=train_common.sh
source "${SCRIPT_DIR}/train_common.sh"

SCRIPT_SUMMARY="Shared pretraining for every method: collects the demonstration datasets,
trains the image autoencoder and writes its latent features into the datasets.
On success it writes data/datasets/<task>_all/seed_<seed>/pretrain_<mode>.done,
where <mode> is full or debug. Running it again redoes all three steps."

parse_train_args "$@"
clear_pretrain_markers
run_pretraining
write_pretrain_marker
