### Utils ###
library(glmnet)

################
# Simulation Part
################

## 1 Optimization Tools

lasso_glmnet = function(X, y, vlambda = NULL, family = "gaussian", intercept = TRUE,
                        standardization = FALSE, offset = NULL, manual_cv = FALSE,
                        nfolds = 3, validation_weights = NULL, num_lambdas = 10,
                        return_cv_grid = FALSE, fixed_lambda = NULL) {
  # This function performs Lasso regression with either manual cross-validation or cv.glmnet.
  #
  # Inputs:
  # - X: A matrix of predictor variables.
  # - y: A vector of response variables.
  # - vlambda: An optional vector containing weights for the penalty for each feature in X.
  #            If not provided, features are given equal weight.
  # - family: The GLM family (default is "gaussian").
  #           Supported values include "gaussian" (linear regression) and "binomial" (logistic regression), "poisson".
  # - offset: An optional offset (default is NULL).
  # - nfolds: Number of folds for cross-validation (default is 3).
  # - manual_cv: Boolean indicating whether to perform manual cross-validation (default: TRUE).
  # - validation_weights: In manual CV, a vector of length `n` with values 0 or 1 indicating sample inclusion in validation loss.
  # - num_lambdas: In manual CV, number of lambda values to consider in the sequence (default is 10).
  #
  # Outputs:
  # - A list containing:
  #   - coef: The estimated coefficients from the Lasso regression model.
  #   - best_lambda: The best choice of lambda selected via cross-validation.
  
  # If vlambda is not provided, assign equal weight to all features
  if (is.null(vlambda)) {
    nvars = ncol(X)
    penalty_factor = rep(1, nvars)
  } else {
    penalty_factor = vlambda
  }
  
  # Allow a variety of family input 
  family_arg <- if (family %in% c("gaussian", "binomial", "poisson")) {
      family  # Use the string directly for glmnet()
  } else {
      get(family)()  # Convert string to function call, e.g., quasibinomial()
  }
  
  # Normalize penalty factors
  penalty_factor = penalty_factor / max(penalty_factor) 
  
  # Fit at a single specified lambda, bypassing CV entirely
  if (!is.null(fixed_lambda)) {
    fit = glmnet(X, y, alpha = 1, family = family_arg, intercept = intercept,
                 standardize = standardization, penalty.factor = penalty_factor,
                 lambda = fixed_lambda, offset = offset)
    beta = as.vector(coef(fit))
    return(list(coef = beta, best_lambda = fixed_lambda))
  }

  # Use built-in `cv.glmnet` if manual CV is not required
  if (!manual_cv) {
    cv_fit = cv.glmnet(X, y, alpha = 1, family = family_arg, intercept = intercept, standardize = standardization,
                       penalty.factor = penalty_factor, lambda.min.ratio = 0.01,
                       offset = offset)
    
    best_lambda = cv_fit$lambda.min
    beta = as.vector(coef(cv_fit, s = "lambda.min")) 
    
    return(list(coef = beta, best_lambda = best_lambda))
  }
  
  # Calculate lambda_max
  sx = safe_scale(X)
  
  if (family == "gaussian") {
    sy = as.vector(scale(y))
    lambda_max = max(abs(colSums(sx * sy))) / nrow(X)
  } else if (family %in% c("binomial","quasibinomial")) {
    p_hat = mean(y)
    sy = y - p_hat
    lambda_max = max(abs(colSums(sx * sy))) / nrow(X)
  } else if (family == "poisson") {
    y_mean = mean(y)
    sy = y - y_mean  # Poisson gradient at zero
    lambda_max = max(abs(colSums(sx * sy))) / nrow(X)  
  } else {
    stop("Unsupported family. Only 'gaussian', 'binomial', and 'poisson' are supported.")
  }
  
  # Generate lambda sequence (1000:1 range; glmnet uses 10000:1 for n>p, 100:1 for n<p)
  lambda_min = lambda_max * 0.001
  lambda_seq = exp(seq(log(lambda_max), log(lambda_min), length.out = num_lambdas))
  
  # Manual Cross-Validation Setup
  n = nrow(X)
  if (is.null(validation_weights)) {
    validation_weights = rep(1, n)
  }
  
  target_indices = which(validation_weights == 1) 
  fold_ids = sample(rep(1:nfolds, length.out = length(target_indices)))  
  cv_errors = numeric(length(lambda_seq))
  
  for (fold in 1:nfolds) {
    val_idx = target_indices[fold_ids == fold]  
    train_idx = setdiff(1:nrow(X), val_idx)  

    X_train = X[train_idx, ]
    y_train = y[train_idx]
    X_val = X[val_idx, ]
    y_val = y[val_idx]
    offset_train = if (!is.null(offset)) offset[train_idx] else NULL
    offset_val = if (!is.null(offset)) offset[val_idx] else NULL
    
    for (i in seq_along(lambda_seq)) {
      lambda = lambda_seq[i]
      fit = glmnet(X_train, y_train, alpha = 1, family = family_arg, intercept = intercept,
                   standardize = standardization, penalty.factor = penalty_factor, lambda = lambda, offset = offset_train) 
      predictions = predict(fit, X_val, newoffset = offset_val)
      
      if (family == "gaussian") {
        cv_errors[i] = cv_errors[i] + mean((y_val - predictions)^2)
      } else if (family %in% c("binomial", "quasibinomial")) {
        probabilities = pmin(pmax(1 / (1 + exp(-predictions)), 1e-10), 1 - 1e-10)
        cv_errors[i] = cv_errors[i] + mean(-(y_val * log(probabilities) + (1 - y_val) * log(1 - probabilities)))
      } else if (family == "poisson") {
        predictions = exp(predictions)  # Poisson predicted mean
        epsilon = 1e-10 # Define a small epsilon to avoid log(0) issues
        y_val_safe = ifelse(y_val == 0, epsilon, y_val)
        deviance_values = 2 * (y_val_safe * log(y_val_safe / predictions) - (y_val_safe - predictions))
        deviance_values[is.na(deviance_values)] <- 0
        cv_errors[i] = cv_errors[i] + sum(deviance_values, na.rm = TRUE)
      }
    }
  }
  
  cv_errors = cv_errors / nfolds
  
  best_lambda_idx = which.min(cv_errors)
  best_lambda = lambda_seq[best_lambda_idx]
  
  final_fit = glmnet(X, y, alpha = 1, family = family_arg, intercept = intercept,
                     standardize = standardization, penalty.factor = penalty_factor, lambda = best_lambda, offset = offset)
  beta = as.vector(coef(final_fit))

  if (return_cv_grid) {
    fit_all = glmnet(X, y, alpha = 1, family = family_arg, intercept = intercept,
                     standardize = standardization, penalty.factor = penalty_factor,
                     lambda = lambda_seq, offset = offset)
    all_coefs = as.matrix(coef(fit_all))
    return(list(coef = beta, best_lambda = best_lambda,
                cv_errors = cv_errors, lambda_seq = lambda_seq, all_coefs = all_coefs))
  }

  return(list(coef = beta, best_lambda = best_lambda))
}

safe_scale = function(X){
  constant_cols = apply(X, 2, function(col) length(unique(col)) == 1) # Column with same value
  X_scaled = scale(X)
  X_scaled[, constant_cols] = 1
  return(X_scaled)
}

## 2 TransMission Algorithm Utilities

# Using change of variable to transform the TransMission problem into a standard weighted Lasso problem
create_TF_data = function(y, y0, X, X0){
  # Input:
  # X: a list of source design matrices
  # X0: the target design matrix
  # y: a list of source design responses
  # y0: the target response
  # Output:
  # y_TF: Transformed y following the TF framework
  # X_TF: Transformed X following the TF framework
  
  ### Stack X 
  K = length(X)
  
  # Add X0 to the end of the list
  Xapp = X
  Xapp[[K+1]] = X0
  
  # Get the dimensions of each matrix in the list
  dimensions = lapply(Xapp, dim)
  
  # Create a list of matrices filled with zeros
  zeros_list = lapply(dimensions, function(d) matrix(0, nrow = d[1], ncol = d[2]))
  
  # Initialize an empty list to store the final matrix
  X_final = list()
  
  # Loop through each element in the list, adding the appropriate matrices
  for (i in 1:(K + 1)) {
    row_list = list()
    for (j in 1:(K + 1)) {
      if (j == i) {
        row_list[[j]] = Xapp[[i]]
      } else if(j == K + 1) {
        row_list[[j]] = Xapp[[i]]
      } else {
        row_list[[j]] = zeros_list[[i]]
      }
    }
    X_final[[i]] = do.call(cbind, row_list)
  }
  
  # Combine the rows to get the final matrix
  X_final = do.call(rbind, X_final)
  
  ### Stack y
  y[[K+1]] = y0
  y_final = do.call(c, y)
  
  res = list()
  res$y_TF = y_final
  res$X_TF = X_final
  return(res)
}

### Function to create the penalty vector for the TF data
create_vlambda = function(X, X0, source_target_ratio = 1) {
  # Create a penalty vector for TransMission or related algorithms.
  #
  # Inputs:
  # - X: A list of source task design matrices. Each element is a source design matrix.
  # - X0: Target task design matrix.
  # - source_target_ratio: A scalar tuning parameter to adjust the penalty ratio between
  #                        source tasks and the target task (default: 1).
  #
  # Outputs:
  # - result: A penalty vector with adjusted penalties for source and target tasks.
  
  N = sum(sapply(X, nrow)) + nrow(X0)  # Total number of samples across all tasks
  
  # Detect intercept column in X0 (assumes intercept is the first column if all ones)
  has_intercept_X0 = all(X0[, 1] == 1)
  
  # Detect intercept column in each X source (assumes first column is intercept if all ones)
  has_intercept_X = sapply(X, function(x) all(x[, 1] == 1))
  
  # Calculate penalties for source tasks based on theoretical results
  source_values = sapply(X, function(x) nrow(x) / N * sqrt(log(ncol(x)) / nrow(X0)))
  
  # Create penalty vector for source tasks
  source_penalties = unlist(lapply(1:length(X), function(i) {
    if (has_intercept_X[i]) {
      return(c(0, rep(source_values[i], ncol(X[[i]]) - 1)))  # No penalty for intercept
    } else {
      return(rep(source_values[i], ncol(X[[i]])))  # Regular penalty
    }
  }))
  
  # Adjust penalties for target task
  global_lambda = sqrt(log(ncol(X0)) / N) 
  
  # Create penalty vector for target task
  if (has_intercept_X0) {
    target_penalties = c(0, rep(global_lambda, ncol(X0) - 1))  # No penalty for intercept
  } else {
    target_penalties = rep(global_lambda, ncol(X0))
  }
  
  # Combine penalty vectors (with specified source-target ratio)
  result = c(source_penalties * source_target_ratio, target_penalties)
  
  return(result)
}

create_validation_weights = function(X, X0) {
  # Create a validation weights vector for manual cross-validation.
  #
  # Inputs:
  # - X: A list of source task design matrices. Each element is a source design matrix.
  # - X0: Target task design matrix.
  #
  # Outputs:
  # - weights: A vector of length `N` (total number of samples), where:
  #            - 0 corresponds to source task samples (not used in validation).
  #            - 1 corresponds to target task samples (used in validation).
  
  # Total number of samples in source tasks
  n_source = sum(sapply(X, nrow))
  
  # Number of samples in target task
  n_target = nrow(X0)
  
  # Create the weights vector
  weights = c(rep(0, n_source), rep(1, n_target))
  
  return(weights)
}

## 3 Evaluation and Baseline Utilities

l2_norm_error = function(x, beta) {
  return(sum((x - beta)^2))
}

Single_lasso = function(dataset, family = "gaussian", intercept = TRUE, standardization = FALSE) {
  X0 = if (intercept) cbind(1, dataset$X0) else dataset$X0
  res = lasso_glmnet(X0, dataset$y0, family = family, intercept = FALSE, standardization = standardization)
  return(list(coef = res$coef))
}

### Utils for calculating the communication-efficient TransMission estimator
calculate_debiased_statistics <- function(X, y, family = "gaussian", standardize = FALSE) {
  # X should be the design matrix without intercept

  # Check for hdi package
  if (!requireNamespace("hdi", quietly = TRUE)) {
    stop("The 'hdi' package is required but not installed. Please install it using install.packages('hdi').")
  }
  library(hdi)
  # Fit the debiased LASSO using the hdi package
  fit_lasso <- lasso.proj(X, y, family = family, standardize = standardize)
  # Extract the debiased coefficients
  conf_int <- confint(fit_lasso, level = 0.95)
  beta_debiased <- rowMeans(conf_int)  # Mean of confidence intervals

  return(beta_debiased)
}
