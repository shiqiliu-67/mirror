#!/usr/bin/env bash
# LaLiGAN baseline, adapted to the MIRROR model and group: symmetry discovery,
# figures and symmetry scores, and the EBC-LaLiGAN policies at C16, C8, C4 and
# C2 with their evaluation.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=train_common.sh
source "${SCRIPT_DIR}/train_common.sh"

SCRIPT_SUMMARY="LaLiGAN baseline (adversarial and identity losses): trains the symmetry
model (configs/symmetry/<task>_laligan.yaml), renders its figures, trains and
evaluates the EBC-LaLiGAN policies at C16, C8, C4 and C2, and computes the
symmetry scores."

parse_train_args "$@"
run_learned_symmetry_method laligan
