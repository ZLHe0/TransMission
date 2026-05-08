# TransMission

Implementation of the TransMission and D-TransMission transfer learning algorithms (He et al., JMLR 2025).

## Directory Layout

```
TransMission_code/
├── src/
│   ├── transmission_algorithm.R         ← TransMission() and DTransMission()
│   ├── transmission_algorithm_parallel.R ← parallel DTransMission (multi-core)
│   ├── data_generation.R                ← synthetic data generators
│   └── utils.R                          ← lasso_glmnet, CV utilities, debiased stats
├── simulation/                          ← main-paper simulation scripts
│   ├── ctrans_simulation.R/.sh          ← Tables 1 & 2 (Gaussian + logistic)
│   ├── ctrans_cov_strength.R/.sh        ← Table 1, covariate shift strength (ρ)
│   └── dtrans_simulation.R/.sh          ← Table 1b (D-TransMission)
└── tests/
    ├── test_ctrans_gaussian.sh          ← quick smoke test (Gaussian, 5 reps)
    └── test_mnist.sh                    ← quick smoke test (MNIST, 3 reps)
```

## Quick Start

### 1. Gaussian simulation (Table 1)
```bash
bash simulation/ctrans_simulation.sh
# Or run directly:
# Rscript simulation/ctrans_simulation.R gaussian 4 150 random_covariance 0.3 50
```

### 2. Logistic simulation (Table 2)
```bash
# Rscript simulation/ctrans_simulation.R binomial 4 150 random_covariance 0.3 50
```

### 3. D-TransMission simulation (Table 1b)
```bash
bash simulation/dtrans_simulation.sh
```

### 4. Smoke test
```bash
bash tests/test_ctrans_gaussian.sh        # 5 replicates
```

## Core API

```r
source("src/utils.R")
source("src/data_generation.R")
source("src/transmission_algorithm.R")

# Generate synthetic data
data <- generate_data(
  hk_strength = 10, K = 4, n0 = 150, n = rep(200, 4),
  p = 500, s = 16, spar = 50,
  family = "gaussian", cov_func = "random_covariance",
  cov_shift_strength = 0.3
)

# Run TransMission
result <- TransMission(dataset = data, family = "gaussian",
                       intercept = FALSE, constraint = FALSE, manual_cv = TRUE)

# Run D-TransMission
result_d <- DTransMission(dataset = data, family = "gaussian",
                          intercept = FALSE, estimator_type = "scad")
```

## Dependencies

```r
install.packages(c("glmnet", "MASS", "parallel", "ggplot2",
                   "gridExtra", "reshape2", "dplyr", "tidyr"))
```
