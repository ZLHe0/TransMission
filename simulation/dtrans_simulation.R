##### Simulation: D-TransMission vs TransMission vs source sample size — Table 1b #####
# Args: family K n0 cov_structure

rm(list = ls())

library(glmnet)
library(ggplot2)
library(MASS)

source('src/utils.R')
source('src/data_generation.R')
source('src/transmission_algorithm.R')

args          <- commandArgs(trailingOnly = TRUE)
family        <- args[1]
K             <- as.numeric(args[2])
n0            <- as.numeric(args[3])
cov_structure <- args[4]

h                  <- 5
spar               <- 50
num_replicates     <- 50
p                  <- 500
s                  <- 16
cov_shift_strength <- 0.3
source_sample_sizes <- list(rep(50,K), rep(100,K), rep(150,K), rep(200,K), rep(250,K), rep(300,K))
manual_cv          <- TRUE

methods            <- c("DTransMission", "TransMission")
estimation_errors  <- list()
additional_metrics <- list()

for (n in source_sample_sizes) {
  errors  <- matrix(0, nrow = num_replicates, ncol = length(methods))
  metrics <- matrix(0, nrow = num_replicates, ncol = length(methods))

  for (replicate in 1:num_replicates) {
    set.seed(replicate)
    data <- generate_data(
      hk_strength = h, K = K, spar = spar, n0 = n0, n = n, p = p, s = s,
      random_assign = TRUE, seed = replicate, abs_signal = FALSE,
      cov_func = cov_structure, family = family, cov_shift_strength = cov_shift_strength
    )
    test_data <- generate_data(
      hk_strength = h, K = K, spar = spar, n0 = n0, n = n, p = p, s = s,
      random_assign = TRUE, seed = replicate + 1, abs_signal = FALSE,
      cov_func = cov_structure, family = family, cov_shift_strength = cov_shift_strength
    )

    results <- list(
      DTransMission = DTransMission(dataset = data, family = family, standardization = FALSE,
                                    constraint = FALSE, intercept = FALSE, manual_cv = manual_cv,
                                    estimator_type = "scad"),
      TransMission  = TransMission(dataset = data, family = family, standardization = FALSE,
                                   constraint = FALSE, intercept = FALSE, manual_cv = manual_cv)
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

  key <- paste0("n_", n[1])
  estimation_errors[[key]]  <- colMeans(errors)
  additional_metrics[[key]] <- colMeans(metrics)
  cat(sprintf("n_S=%d done.\n", n[1]))
}

plot_data_error <- data.frame(
  n_val  = rep(sapply(source_sample_sizes, `[`, 1), each = length(methods)),
  Error  = unlist(estimation_errors),
  Method = rep(methods, times = length(source_sample_sizes))
)
plot_data_metric <- data.frame(
  n_val  = rep(sapply(source_sample_sizes, `[`, 1), each = length(methods)),
  Metric = unlist(additional_metrics),
  Method = rep(methods, times = length(source_sample_sizes))
)

metric_label <- if (family == "gaussian") "Prediction Error (MSE)" else "Classification Accuracy"

estimation_plot <- ggplot(plot_data_error, aes(x = n_val, y = Error, color = Method)) +
  geom_line() + geom_point() +
  labs(title = "Estimation Error vs Source Sample Size", x = "Source Sample Size", y = "L2 Estimation Error")

metric_plot <- ggplot(plot_data_metric, aes(x = n_val, y = Metric, color = Method)) +
  geom_line() + geom_point() +
  labs(title = metric_label, x = "Source Sample Size", y = metric_label)

dir.create("Simulation_Figures", showWarnings = FALSE)
dir.create("Simulation_Data",    showWarnings = FALSE)

tag <- paste0(family, "_K", K, "_n0", n0, "_cov_", cov_structure, "_shift", cov_shift_strength)
ggsave(paste0("Simulation_Figures/dtrans_estimation_error_", tag, ".png"), estimation_plot)
ggsave(paste0("Simulation_Figures/dtrans_metric_", tag, ".png"), metric_plot)
write.csv(plot_data_error,  paste0("Simulation_Data/dtrans_estimation_error_", tag, ".csv"),  row.names = FALSE)
write.csv(plot_data_metric, paste0("Simulation_Data/dtrans_metric_", tag, ".csv"), row.names = FALSE)

cat("Done.\n")
