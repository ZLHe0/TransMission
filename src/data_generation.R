# Data Generation Tools
# Note: These functions rely on utility functions defined in `utils.R`. 
# Make sure to source `utils.R` before using these functions.
# Example: source("utils.R")

generate_data = function(hk_strength, K, spar = 100, p = 500, n0 = 150, n = NULL, s = 16, seed = 1,
                         cov_func = c('toeplitz_covariance', 'weighted_covariance', 'random_covariance', 'identity_covariance'),
                         cov_shift_strength = 0.3,
                         abs_signal = FALSE, random_assign = FALSE, family = "gaussian", 
                         alpha_beta_range = c(0.001, 0.1),
                         error_dist = "normal", t_df = 3,
                         shift_pattern = "sparse",
                         shift_num_blocks = 5,
                         shift_block_size = 10,
                         shift_decay_rate = 0.5,
                         shift_num_primary = 10,
                         shift_num_secondary = 40,
                         shift_correlation = 0.5,
                         shift_lognormal_sigma = 1.0) {
  # Generate synthetic data for regression tasks, supporting Gaussian, Binomial, Negative Binomial, and Beta-Binomial models.
  #
  # Inputs:
  # - hk_strength: Strength of non-transferable signal (hk).
  # - K: Number of source datasets.
  # - spar: Sparsity of the non-transferable signal.
  # - p: Number of features (default: 500).
  # - n0: Number of samples in the target dataset (default: 150).
  # - n: Vector of sample sizes for each source dataset (default: NULL).
  # - s: Number of non-zero elements in the true coefficient vector (default: 16).
  # - cov_func: Function to generate covariance matrices for source data.
  # - abs_signal: Boolean. If TRUE, add a non-zero mean to the noise.
  # - random_assign: Boolean. If TRUE, randomly assign noise to features.
  # - family: The GLM family to use for the response.
  # - alpha0_range, beta0_range: Range for randomizing alpha0 and beta0 across sources.
  #
  # Outputs:
  # - A list containing generated data (design matrices, response vectors, coefficients).
  
  # Load required library
  require(MASS)

  # Generate beta (true coefficients for target task)
  beta = c(rep(0.3, s), rep(0, p - s))

  # Load covariance functions for source data
  cov_func <- match.arg(cov_func)
  cov_func <- get(cov_func)  # Retrieve the function by name

  set.seed(seed)
  
  # Generate target data
  X0 = matrix(rnorm(n0 * p), nrow = n0, ncol = p)
  eta0 = X0 %*% beta  # Linear predictor

  if (family == "gaussian") {
    eps0 = rnorm(n0)
    y0 = eta0 + eps0
  } else if (family == "binomial") {
    prob0 = 1 / (1 + exp(-eta0))
    y0 = rbinom(n0, size = 1, prob = prob0)
  } else if (family == "negative_binomial") {
    mu0 = exp(eta0)  # Convert linear predictor to mean
    y0 = rpois(n0, lambda = mu0)
  } else if (family == "beta_binomial") {
    alpha0 = 0.1
    beta0 = 0.1
    alpha_target = alpha0 * (exp(eta0) / (1 + exp(eta0)))
    beta_target = beta0 * (1 - exp(eta0) / (1 + exp(eta0)))
    set.seed(seed)
    p0 = rbeta(n0, shape1 = alpha_target, shape2 = beta_target)
    set.seed(seed)
    y0 = rbinom(n0, size = 1, prob = p0)  # Sample response
  } else {
    stop("Unsupported family. Use 'gaussian', 'binomial', 'negative_binomial', or 'beta_binomial'.")
  }

  if (is.null(n)) {
    return(list(X0 = X0, y0 = y0, X = NULL, y = NULL, w = NULL, beta = beta))
  }  

  # Generate source-specific parameters
  X = list()
  y = list()
  w = list()

  # Paramter range for beta-binomial distribution
  alpha_values <- 10^seq(log10(alpha_beta_range[1]), log10(alpha_beta_range[2]), length.out = K)
  beta_values <- alpha_values  # Set beta_k equal to alpha_k

  # Generate correlated shifts across all tasks if needed (before loop)
  if (shift_pattern == "correlated") {
    shifts_matrix = generate_correlated_shifts(K, p, hk_strength, spar, shift_correlation, seed + 1000)
  }

  for (k in 1:K) {
    # Generate covariance matrix for source data
    Sigma = cov_func(p, k, K, cov_shift_strength)
    X_k = MASS::mvrnorm(n = n[k], mu = rep(0, p), Sigma = Sigma)
    X[[k]] = X_k

    set.seed(seed + k)
    # Generate error vector
    if (error_dist == "normal") {
      eps = rnorm(n[k])
    } else if (error_dist == "t") {
      eps = rt(n[k], df = t_df)
    } else {
      stop("Unsupported error_dist. Use 'normal' or 't'.")
    }

    # Generate shift vector based on pattern
    if (shift_pattern == "sparse") {
      if (abs_signal) {
        xi = rnorm(p, mean = hk_strength / spar, sd = hk_strength / spar)
      } else {
        xi = rnorm(p, mean = 0, sd = hk_strength / spar)
      }
      if (random_assign) {
        set.seed(seed + k)
        H_k = sample(1:p, spar, replace = FALSE)
        xi = xi * (1:p %in% H_k)
      } else {
        H_k = 1:spar
        xi = xi * (1:p %in% H_k)
      }
    } else if (shift_pattern == "block") {
      xi = generate_block_shift(p, hk_strength, shift_num_blocks, shift_block_size, seed + k)
    } else if (shift_pattern == "decay") {
      xi = generate_decay_shift(p, hk_strength, shift_decay_rate, seed + k)
    } else if (shift_pattern == "hierarchical") {
      xi = generate_hierarchical_shift(p, hk_strength, shift_num_primary, shift_num_secondary, seed + k)
    } else if (shift_pattern == "correlated") {
      xi = shifts_matrix[k, ]
    } else if (shift_pattern == "lognormal") {
      xi = generate_lognormal_shift(p, hk_strength, shift_lognormal_sigma, seed + k)
    } else {
      stop(paste("Unsupported shift_pattern:", shift_pattern))
    }

    w_k = beta + xi

    w[[k]] = w_k

    # Generate response for source task
    eta_k = X_k %*% w_k

    set.seed(seed + k)
    
    if (family == "gaussian") {
      y[[k]] = eta_k + eps
    } else if (family == "binomial") {
      prob_k = 1 / (1 + exp(-eta_k))
      y[[k]] = rbinom(n[k], size = 1, prob = prob_k)
    } else if (family == "negative_binomial") {
      mu_k = exp(eta_k)
      y[[k]] = rpois(n[k], lambda = mu_k)
    } else if (family == "beta_binomial") {
      # Generate unique alpha_k and beta_k for each source
      # alpha_k = alpha_values[k]
      alpha_k = 0.1 ### TEST
      beta_k = beta_values[k]
      # Compute Beta distribution parameters
      alpha_source = alpha_k * (exp(eta_k) / (1 + exp(eta_k)))
      beta_source = beta_k * (1 - exp(eta_k) / (1 + exp(eta_k)))
      set.seed(seed + k)
      # Sample p_k from Beta distribution
      p_k = rbeta(n[k], shape1 = alpha_source, shape2 = beta_source)
      set.seed(seed + k)
      # Generate binary response from Bernoulli trials
      y[[k]] = rbinom(n[k], size = 1, prob = p_k)
    }
  }

  # Return the generated data
  return(list(X0 = X0, y0 = y0, X = X, y = y, w = w, beta = beta))
}


### Covariance matrices generation
# Function to generate random matrix
random_covariance = function(p, k, K, strength=0.3) {  ### TEST: standardization
  # Generate A^(k) with given probabilities
  A_k = matrix(rbinom(p*p, 1, strength) * strength, ncol=p)
  
  # Compute raw covariance
  sigma_k = t(A_k) %*% A_k + diag(p)
  
  # Standardize by dividing each element by the square root of the product of diagonal elements ### TEST
  D = diag(sigma_k)  # Extract diagonal elements
  sigma_k = sigma_k / sqrt(outer(D, D, FUN="*"))  # Normalize each entry
  
  return(sigma_k)
}

# Function to calculate identity covariance matrix
identity_covariance = function(p, k, K, strength=NULL) {
  # Create an identity matrix of size p x p
  Sigma = diag(p)
  return(Sigma)
}


### Shift generator functions

generate_block_shift = function(p, hk_strength, num_blocks = 5, block_size = 10, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  xi = rep(0, p)
  available_blocks = floor((p - 1) / block_size) + 1
  num_blocks_actual = min(num_blocks, available_blocks)
  shifted_blocks = sample(1:available_blocks, num_blocks_actual, replace = FALSE)
  for (block_idx in shifted_blocks) {
    start_idx = (block_idx - 1) * block_size + 1
    end_idx = min(block_idx * block_size, p)
    block_shift = rnorm(1, mean = 0, sd = hk_strength / sqrt(num_blocks_actual))
    xi[start_idx:end_idx] = block_shift
  }
  return(xi)
}

generate_decay_shift = function(p, hk_strength, decay_rate = 0.5, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  decay_weights = exp(-decay_rate * (1:p) / p)
  xi = sapply(1:p, function(j) rnorm(1, mean = 0, sd = hk_strength * decay_weights[j] / 10))
  return(xi)
}

generate_hierarchical_shift = function(p, hk_strength, num_primary = 10, num_secondary = 40, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  xi = rep(0, p)
  primary_indices = sample(1:p, num_primary, replace = FALSE)
  xi[primary_indices] = rnorm(num_primary, mean = 0, sd = 3 * hk_strength / num_primary)
  remaining = setdiff(1:p, primary_indices)
  secondary_indices = sample(remaining, num_secondary, replace = FALSE)
  xi[secondary_indices] = rnorm(num_secondary, mean = 0, sd = 0.5 * hk_strength / num_secondary)
  return(xi)
}

generate_lognormal_shift = function(p, hk_strength, lognormal_sigma = 1.0, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  target_energy <- hk_strength^2 / 50
  mu <- (log(target_energy / p) - 2 * lognormal_sigma^2) / 2
  magnitudes <- exp(rnorm(p, mean = mu, sd = lognormal_sigma))
  signs <- sample(c(-1, 1), p, replace = TRUE)
  return(signs * magnitudes)
}

generate_correlated_shifts = function(K, p, hk_strength, spar = 50, correlation = 0.5, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  H = sample(1:p, spar, replace = FALSE)
  Sigma = matrix(correlation, nrow = K, ncol = K)
  diag(Sigma) = 1
  shifts_matrix = matrix(0, nrow = K, ncol = p)
  for (j in H) {
    shifts_matrix[, j] = MASS::mvrnorm(n = 1, mu = rep(0, K), Sigma = (hk_strength / spar)^2 * Sigma)
  }
  return(shifts_matrix)
}