#!/usr/bin/env bash
# EBC-ExSym baseline: frame-averaged behavior cloning with the hand-designed
# image-rotation symmetry at C16, C8, C4 and C2, then its evaluation.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=train_common.sh
source "${SCRIPT_DIR}/train_common.sh"

SCRIPT_SUMMARY="EBC-ExSym baseline: trains and evaluates frame-averaged policies with the
hand-designed image-rotation symmetry (mirror.train_policy --model exsym) at C16,
C8, C4 and C2. No symmetry model is trained."

parse_train_args "$@"
ensure_pretraining
train_and_evaluate_policies exsym "$BASE_EXP"
