### (D-)TransMission Algorithm ###
# Note: this implementation of TransMission only applies for standardized data with no intercept,
#   raw data should be preprocessed before being fed into the model.
# Note: These functions rely on utility functions defined in `utils.R`. 
# Make sure to source `utils.R` before using these functions.
# Example: source("utils.R")

# A TransMission framework (He et al. 2024)
TransMission <- function(dataset, family = "gaussian", intercept = TRUE, standardization = FALSE,
                        constraint = FALSE, manual_cv = TRUE, ratio_choice = c(1, 0)) {
  # Perform transfer learning using the TransMission method with a performance constraint.
  #
  # Inputs:
  # - dataset: A list consisting of:
  #     - X0: Target task design matrix (predictors).
  #     - y0: Target task response vector.
  #     - X: A list of source task design matrices (predictors).
  #     - y: A list of source task response vectors.
  # - vlambda: A vector of penalty weights for each feature (optional).
  # - family: The GLM family to use (e.g., "gaussian", "binomial", "poisson").
  # - intercept: Logical. If TRUE, include an intercept in the model.
  # - constraint: Logical. If TRUE, enforce the performance constraint.
  # - manual_cv: Logical. If TRUE, use manual cross-validation for tuning.
  # - ratio_choice: Vector of source-to-target ratios (should start with 1).
  #
  # Outputs:
  # - A list containing:
  #     - coef: Final solution vector (beta) for the target task after applying the constraint.

  # Extract target and source data
  X0 <- dataset$X0
  y0 <- dataset$y0
  X <- dataset$X
  y <- dataset$y
  
  if(standardization){
      cat("Standardization is not supported yet. Using raw input for modelling.\n")
  }

  if (intercept) {
    X0 <- cbind(1, X0)  # Add intercept to target design matrix
    X <- lapply(X, function(mat) cbind(1, mat))  # Add intercept to source design matrices
  }
  
  # Handle the case where the constraint is not enabled
  if (!constraint) {
    # Directly calculate TransMission coefficients using the default ratio = 1
    TF_data <- create_TF_data(y, y0, X, X0)
    y_TF <- TF_data$y_TF
    X_TF <- TF_data$X_TF

    vlambda <- create_vlambda(X, X0, source_target_ratio = 1)

    validation_weights <- create_validation_weights(X, X0)

    res_transmission <- lasso_glmnet(X_TF, y_TF, vlambda = vlambda, family = family,
                                    intercept = FALSE, standardization = FALSE,
                                    manual_cv = manual_cv, 
                                    nfolds = 3, validation_weights = validation_weights, 
                                    num_lambdas = 100)
    p <- ncol(X0)
    transmission_coef <- tail(res_transmission$coef[-1], p)  # Remove intercept
    cat("Constraint not enabled. Using TransMission estimator with ratio = 1.\n")
    return(list(coef = if (intercept) transmission_coef else c(0, transmission_coef)))
  }

  # CV run on target only: used solely to anchor the lambda_T grid
  res_cv     <- lasso_glmnet(X0, y0, family = family, intercept = FALSE, standardization = FALSE)
  fallback_coef <- res_cv$coef[-1]

  # TransMission CV grid (ratio = 1, full lambda path)
  TF_data <- create_TF_data(y, y0, X, X0)
  y_TF <- TF_data$y_TF
  X_TF <- TF_data$X_TF
  vlambda            <- create_vlambda(X, X0, source_target_ratio = 1)
  validation_weights <- create_validation_weights(X, X0)
  res_tf <- lasso_glmnet(X_TF, y_TF, vlambda = vlambda, family = family,
                         intercept = FALSE, standardization = FALSE,
                         manual_cv = manual_cv, nfolds = 3,
                         validation_weights = validation_weights,
                         num_lambdas = 100, return_cv_grid = TRUE)
  lambda_seq <- res_tf$lambda_seq
  cv_errors  <- res_tf$cv_errors
  all_coefs  <- res_tf$all_coefs
  p <- ncol(X0)

  # Standardize X0 for score computation (done once)
  X0_sd  <- apply(X0, 2, function(x) ifelse(sd(x) == 0, 1, sd(x)))
  X0_std <- scale(X0, center = colMeans(X0), scale = X0_sd)

  # lambda_T grid: geometric sequence spanning ±1 order of magnitude around anchor
  lambda_T_grid <- exp(seq(log(res_cv$best_lambda * 0.1),
                            log(res_cv$best_lambda * 10),
                            length.out = 20))

  # Joint (lambda_0, lambda_T) selection: for each lambda_T recompute beta_T^(0) at that penalty
  best_val   <- Inf
  final_coef <- NULL
  for (lambda_T in lambda_T_grid) {
    res_st        <- lasso_glmnet(X0, y0, family = family, intercept = FALSE,
                                  standardization = FALSE, fixed_lambda = lambda_T)
    st_coef       <- res_st$coef[-1]
    s_hat         <- sum(abs(st_coef) > 1e-8)
    sparsity_bound <- sum(abs(st_coef)) + s_hat * lambda_T
    for (i in seq_along(lambda_seq)) {
      beta_i    <- as.numeric(tail(all_coefs[-1, i], p))
      eta       <- X0_std %*% beta_i
      psi_prime <- switch(family,
                          "gaussian"      = eta,
                          "binomial"      = 1 / (1 + exp(-eta)),
                          "quasibinomial" = 1 / (1 + exp(-eta)),
                          "poisson"       = exp(eta),
                          stop("Unsupported family"))
      score_inf <- max(abs(t(X0_std) %*% (y0 - psi_prime) / nrow(X0_std)))
      if (score_inf <= lambda_T && sum(abs(beta_i)) <= sparsity_bound) {
        if (cv_errors[i] < best_val) {
          best_val   <- cv_errors[i]
          final_coef <- beta_i
        }
      }
    }
  }

  # Fallback to CV single-task estimator if no model satisfies the constraint
  if (is.null(final_coef)) {
    cat("No model satisfies the constraint. Using single-task estimator.\n")
    final_coef <- fallback_coef
  } else {
    cat("Constraint-based selection: found a valid TransMission model.\n")
  }

  # Return the results
  return(list(coef = if (intercept) final_coef else c(0, final_coef)))
}

# A Distributed TransMission framework
# Currently only support the linear case

DTransMission = function(dataset, family = "gaussian", intercept = TRUE, standardization = FALSE,
                        estimator_type = c("despar_lasso", "scad"), constraint=FALSE,
                        manual_cv = TRUE, ratio_choice = c(1, 0)){
  # Inputs:
  # - dataset: A list containing:
  #     - X0: Target task design matrix (predictors), a matrix of dimension (n0 x p).
  #     - y0: Target task response vector of length n0.
  #     - X: A list of K source task design matrices, each of dimension (nk x p).
  #     - y: A list of K source task response vectors, each of length nk.
  #     The data should be preprocessed (standardized and optionally with intercepts added) 
  #     before being fed into this method.
  # - family: The GLM family to use for the model (default is "gaussian").
  #           Supported values include "gaussian" (linear regression), 
  #           "binomial" (logistic regression), and "poisson".
  # - intercept: Boolean. If TRUE (default), an intercept column of 1s is added 
  #              to both the target and source design matrices.
  # - manual_cv: Boolean. If TRUE (default), enables manual cross-validation to 
  #              optimize hyperparameters.
  # - source_target_ratio: A scalar tuning parameter (default is 1) that adjusts 
  #                        the relative penalty weight between source and target tasks.
  #
  # Outputs:
  # - A list containing:
  #     - coef: Final coefficient vector (beta) for the target task, including the intercept if specified.
  #     - baseline_coef: (Optional) Placeholder for additional results, e.g., single-task solution or 
  #                      intermediate metrics (default is NULL).

  estimator_type = match.arg(estimator_type)  

  # Extract target and source data from the input data object
  X0 = dataset$X0
  y0 = dataset$y0
  X = dataset$X
  y = dataset$y
  
  if(standardization){
      cat("Standardization is not supported yet. Using raw input for modelling.\n")
  }
  
  if(intercept){
    # Add intercept to the target design matrix
    X0 = cbind(1, X0)  
    # Add intercept to each source design matrix in the list
    X = lapply(X, function(mat) cbind(1, mat))  
  }
  
  # Construct matrix for TransMission regression
  y_d = list()
  x_d = list()
  
  K = length(X)
  for(k in 1:K){
    Xk = X[[k]]
    yk = y[[k]]
    nk = nrow(Xk)
    pk = ncol(Xk)
    if(estimator_type=="despar_lasso"){
      # Compute debiased coefficients for the current source
      beta_debiased <- calculate_debiased_statistics(Xk, yk, family=family)
      
      # Construct debiased summary statistics
      y_d[[k]] <- sqrt(nk) * beta_debiased  # Debiased response
      x_d[[k]] <- sqrt(nk) * diag(pk)  # Identity matrix scaled by sample size
    }else{
      # For an efficient implementation of SCAD, we use a simplified LLA (local linear approximation) with a = 3.7.
      res_k = lasso_glmnet(Xk, yk, family=family, intercept=FALSE, standardization=FALSE) # Fit a lasso regression to obtain the initial choice of lambda
      init_lambda = res_k$best_lambda
      init_coef = res_k$coef[1:ncol(Xk)]
      vlambda_d = rep(init_lambda, ncol(Xk)) # Calculate the approximate SCAD penalty function using the idea of LLA
      vlambda_d[abs(init_coef) > 3.7 * init_lambda] = 0
      res_k_scad = lasso_glmnet(Xk, yk, family=family, intercept=FALSE, standardization=FALSE, vlambda=vlambda_d) # Apply the new penalty function
      y_d[[k]] = sqrt(nk) * as.numeric(res_k_scad$coef[1:ncol(Xk)])
      x_d[[k]] = sqrt(nk) * diag(pk)
    }
  }
  
  if(!constraint){
    # Stack the source data (summary statistics) and the target data following the TF framework
    TF_data = create_TF_data(y_d, y0, x_d, X0)
    y_TF = TF_data$y_TF
    X_TF = TF_data$X_TF
    vlambda = create_vlambda(x_d, X0, source_target_ratio=1)  # Function to calculate penalty weights
    
    validation_weights = create_validation_weights(x_d, X0)
    
    # Perform Lasso (or equivalent GLM with penalty) on the combined dataset
    res_transmission = lasso_glmnet(X_TF, y_TF, vlambda=vlambda, family=family, intercept = FALSE, standardization = FALSE,
                                 manual_cv = manual_cv, nfolds = 3, validation_weights = validation_weights,
                                 num_lambdas = 10)
    
    # Extract the last `p` elements corresponding to the target coefficients
    p = ncol(X0)  # Number of features (including the intercept) in the target task
    transmission_coef = tail(res_transmission$coef[-1], p) # Remove default intercept
    return(list(coef = if (intercept) transmission_coef else c(0, transmission_coef)))
  }
  
  # CV run on target only: used solely to anchor the lambda_T grid
  res_cv        <- lasso_glmnet(X0, y0, family = family, intercept = FALSE, standardization = FALSE)
  fallback_coef <- res_cv$coef[-1]

  # D-TransMission CV grid (ratio = 1, full lambda path)
  TF_data = create_TF_data(y_d, y0, x_d, X0)
  y_TF <- TF_data$y_TF
  X_TF <- TF_data$X_TF
  vlambda            = create_vlambda(x_d, X0, source_target_ratio = 1)
  validation_weights = create_validation_weights(x_d, X0)
  res_tf <- lasso_glmnet(X_TF, y_TF, vlambda = vlambda, family = family,
                         intercept = FALSE, standardization = FALSE,
                         manual_cv = manual_cv, nfolds = 3,
                         validation_weights = validation_weights,
                         num_lambdas = 100, return_cv_grid = TRUE)
  lambda_seq <- res_tf$lambda_seq
  cv_errors  <- res_tf$cv_errors
  all_coefs  <- res_tf$all_coefs
  p <- ncol(X0)

  # Standardize X0 for score computation (done once)
  X0_sd  <- apply(X0, 2, function(x) ifelse(sd(x) == 0, 1, sd(x)))
  X0_std <- scale(X0, center = colMeans(X0), scale = X0_sd)

  # lambda_T grid: geometric sequence spanning ±1 order of magnitude around anchor
  lambda_T_grid <- exp(seq(log(res_cv$best_lambda * 0.1),
                            log(res_cv$best_lambda * 10),
                            length.out = 20))

  # Joint (lambda_0, lambda_T) selection: for each lambda_T recompute beta_T^(0) at that penalty
  best_val   <- Inf
  final_coef <- NULL
  for (lambda_T in lambda_T_grid) {
    res_st         <- lasso_glmnet(X0, y0, family = family, intercept = FALSE,
                                   standardization = FALSE, fixed_lambda = lambda_T)
    st_coef        <- res_st$coef[-1]
    s_hat          <- sum(abs(st_coef) > 1e-8)
    sparsity_bound <- sum(abs(st_coef)) + s_hat * lambda_T
    for (i in seq_along(lambda_seq)) {
      beta_i    <- as.numeric(tail(all_coefs[-1, i], p))
      eta       <- X0_std %*% beta_i
      psi_prime <- switch(family,
                          "gaussian"      = eta,
                          "binomial"      = 1 / (1 + exp(-eta)),
                          "quasibinomial" = 1 / (1 + exp(-eta)),
                          "poisson"       = exp(eta),
                          stop("Unsupported family"))
      score_inf <- max(abs(t(X0_std) %*% (y0 - psi_prime) / nrow(X0_std)))
      if (score_inf <= lambda_T && sum(abs(beta_i)) <= sparsity_bound) {
        if (cv_errors[i] < best_val) {
          best_val   <- cv_errors[i]
          final_coef <- beta_i
        }
      }
    }
  }

  # Fallback to CV single-task estimator if no model satisfies the constraint
  if (is.null(final_coef)) {
    cat("No model satisfies the constraint. Using single-task estimator.\n")
    final_coef <- fallback_coef
  } else {
    cat("Constraint-based selection: found a valid TransMission model.\n")
  }

  # Return the results
  return(list(coef = if (intercept) final_coef else c(0, final_coef)))
}
