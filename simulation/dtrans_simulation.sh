#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

FAMILY="gaussian"
K=4
N0=150
COV_STRUCTURE="random_covariance"

echo "Running dtrans simulation with family=$FAMILY, K=$K, n0=$N0, cov=$COV_STRUCTURE"
Rscript dtrans_simulation.R $FAMILY $K $N0 $COV_STRUCTURE
echo "Simulation completed."
