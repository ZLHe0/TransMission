##### Simulation: TransMission performance vs covariate shift strength (rho) — Table 1 #####
# Args: family K n0 cov_structure

rm(list = ls())

library(glmnet)
library(MASS)

source('src/utils.R')
source('src/data_generation.R')
source('src/transmission_algorithm.R')

args           <- commandArgs(trailingOnly = TRUE)
family         <- args[1]
K              <- as.numeric(args[2])
n0             <- as.numeric(args[3])
cov_structure  <- args[4]

h_values               <- c(5, 10, 15, 20)
cov_shift_strength_values <- c(0.1, 0.2, 0.3, 0.4)
spar           <- 50
num_replicates <- 50
p              <- 500
s              <- 16
manual_cv      <- TRUE

methods      <- c("Single_lasso", "TransMission")
results_list <- list()

for (h in h_values) {
  for (cov_shift_strength in cov_shift_strength_values) {
    n       <- rep(200, K)
    errors  <- matrix(0, nrow = num_replicates, ncol = length(methods))
    metrics <- matrix(0, nrow = num_replicates, ncol = length(methods))

    for (replicate in 1:num_replicates) {
      data <- generate_data(
        hk_strength = h, K = K, spar = spar, n0 = n0, n = n, p = p, s = s,
        random_assign = TRUE, seed = replicate, cov_shift_strength = cov_shift_strength,
        abs_signal = FALSE, cov_func = cov_structure, family = family
      )
      test_data <- generate_data(
        hk_strength = h, K = K, spar = spar, n0 = n[1], n = n, p = p, s = s,
        random_assign = TRUE, seed = replicate + 1, cov_shift_strength = cov_shift_strength,
        abs_signal = FALSE, cov_func = cov_structure, family = family
      )

      results <- list(
        Single_lasso = Single_lasso(dataset = data, family = family, intercept = FALSE, standardization = FALSE),
        TransMission = TransMission(dataset = data, family = family, constraint = FALSE,
                                    intercept = FALSE, manual_cv = manual_cv, standardization = FALSE)
      )

      for (i in seq_along(methods)) {
        result <- results[[methods[i]]]
        errors[replicate, i] <- l2_norm_error(result$coef, c(0, data$beta))

        if (family == "gaussian") {
          predicted_y <- test_data$X0 %*% result$coef[-1] + result$coef[1]
          metrics[replicate, i] <- mean((test_data$y0 - predicted_y)^2)
        } else if (family == "binomial") {
          predicted_prob <- 1 / (1 + exp(-test_data$X0 %*% result$coef[-1] - result$coef[1]))
          predicted_y <- ifelse(predicted_prob > 0.5, 1, 0)
          metrics[replicate, i] <- mean(predicted_y == test_data$y0)
        }
      }
    }

    for (i in seq_along(methods)) {
      results_list[[length(results_list) + 1]] <- data.frame(
        h = h, cov_shift_strength = cov_shift_strength,
        Method = methods[i],
        Estimation_Error = mean(errors[, i]),
        Metric = mean(metrics[, i])
      )
    }

    cat(sprintf("h=%d, rho=%.1f done.\n", h, cov_shift_strength))
  }
}

results_df <- do.call(rbind, results_list)

dir.create("Simulation_Data", showWarnings = FALSE)
out <- paste0("Simulation_Data/cov_strength_", family, "_K", K, "_n0", n0, "_cov_", cov_structure, ".csv")
write.csv(results_df, file = out, row.names = FALSE)
cat("Saved:", out, "\n")
