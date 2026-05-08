##### Simulation: TransMission performance vs heterogeneity (h) — Tables 1 & 2 #####
# Args: family K n0 cov_structure cov_shift_strength [num_replicates]
# Example: Rscript ctrans_simulation.R gaussian 4 150 random_covariance 0.3 50

rm(list = ls())

library(glmnet)
library(ggplot2)
library(MASS)

source('src/utils.R')
source('src/data_generation.R')
source('src/transmission_algorithm.R')

args             <- commandArgs(trailingOnly = TRUE)
family           <- args[1]
K                <- as.numeric(args[2])
n0               <- as.numeric(args[3])
cov_structure    <- args[4]
cov_shift_strength <- as.numeric(args[5])
num_replicates   <- if (length(args) >= 6) as.numeric(args[6]) else 50

h_values <- seq(5, 25, by = 5)
spar     <- 50
p        <- 500
s        <- 16
manual_cv <- TRUE

methods           <- c("Single_lasso", "TransMission")
estimation_errors <- list()
additional_metrics <- list()

for (h in h_values) {
  n      <- rep(200, K)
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

    if (replicate %% 5 == 0) {
      cat(sprintf("h = %d, rep = %d: %s\n", h, replicate,
                  paste(methods, round(colMeans(errors[1:replicate, , drop=FALSE]), 4), sep="=", collapse=", ")))
    }
  }

  estimation_errors[[as.character(h)]]  <- colMeans(errors)
  additional_metrics[[as.character(h)]] <- colMeans(metrics)
}

plot_data_error <- data.frame(
  h_val  = rep(h_values, each = length(methods)),
  Error  = unlist(estimation_errors),
  Method = rep(methods, times = length(h_values))
)
plot_data_metric <- data.frame(
  h_val  = rep(h_values, each = length(methods)),
  Metric = unlist(additional_metrics),
  Method = rep(methods, times = length(h_values))
)

metric_label <- if (family == "gaussian") "Prediction Error (MSE)" else "Classification Accuracy"

estimation_plot <- ggplot(plot_data_error, aes(x = h_val, y = Error, color = Method)) +
  geom_line() + geom_point() +
  labs(title = "Estimation Error vs Heterogeneity", x = "Heterogeneity (h)", y = "L2 Estimation Error")

metric_plot <- ggplot(plot_data_metric, aes(x = h_val, y = Metric, color = Method)) +
  geom_line() + geom_point() +
  labs(title = metric_label, x = "Heterogeneity (h)", y = metric_label)

dir.create("Simulation_Figures", showWarnings = FALSE)
dir.create("Simulation_Data",    showWarnings = FALSE)

tag <- paste0(family, "_K", K, "_n0", n0, "_cov_", cov_structure, "_shift", cov_shift_strength)
ggsave(paste0("Simulation_Figures/estimation_error_h_", tag, ".png"), estimation_plot)
ggsave(paste0("Simulation_Figures/metric_h_", tag, ".png"), metric_plot)
write.csv(plot_data_error,  paste0("Simulation_Data/estimation_error_h_", tag, ".csv"),  row.names = FALSE)
write.csv(plot_data_metric, paste0("Simulation_Data/metric_h_", tag, ".csv"), row.names = FALSE)

cat("Done.\n")
