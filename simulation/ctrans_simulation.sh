#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

FAMILY="binomial"
K=4
N0=150
COV_STRUCTURE="random_covariance"
COV_STRENGTH=0.3

echo "Running simulation with family=$FAMILY, K=$K, n0=$N0, cov=$COV_STRUCTURE, strength=$COV_STRENGTH"
Rscript ctrans_simulation.R $FAMILY $K $N0 $COV_STRUCTURE $COV_STRENGTH
echo "Simulation completed."
