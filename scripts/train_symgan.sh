#!/usr/bin/env bash
# SymGAN baseline, adapted to the MIRROR model and group: symmetry discovery,
# figures and symmetry scores, and the EBC-SymGAN policies at C16, C8, C4 and
# C2 with their evaluation.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=train_common.sh
source "${SCRIPT_DIR}/train_common.sh"

SCRIPT_SUMMARY="SymGAN baseline (adversarial loss only): trains the symmetry model
(configs/symmetry/<task>_symgan.yaml), renders its figures, trains and evaluates
the EBC-SymGAN policies at C16, C8, C4 and C2, and computes the symmetry
scores."

parse_train_args "$@"
run_learned_symmetry_method symgan
