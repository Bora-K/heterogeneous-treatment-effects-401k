## ============================================================
## CML 2026 Project — 401(k) Eligibility & Net Financial Assets
## ============================================================

library(hdm)
library(grf)
library(ggplot2)
library(dplyr)
library(patchwork)

set.seed(42)

# ── Data ──────────────────────────────────────────────────────
data(pension)

Y <- pension$net_tfa                        # outcome: net financial assets
A <- pension$e401                           # treatment: 401k eligibility

X <- model.matrix(~ -1 + age + inc + fsize + educ +
                    marr + twoearn + db + pira + hown,
                  data = pension)

cat("n =", nrow(X), "| treated =", sum(A), "| control =", sum(1 - A), "\n")


## ============================================================
## TASK 1 — Causal Forest
## ============================================================

# Fit causal forest (R-learner based, honest splits, 5-fold cross-fitting)
cf <- causal_forest(
  X          = X,
  Y          = Y,
  W          = A,
  num.trees  = 2000,
  num.threads = parallel::detectCores() - 1
)

# CATE predictions (out-of-bag)
tau_hat <- predict(cf, estimate.variance = TRUE)
cate    <- tau_hat$predictions
cate_se <- sqrt(tau_hat$variance.estimates)

cat("\n--- Task 1: CATE summary ---\n")
cat("Mean CATE:", round(mean(cate)), "\n")
cat("SD CATE:  ", round(sd(cate)), "\n")
cat("Min CATE: ", round(min(cate)), "\n")
cat("Max CATE: ", round(max(cate)), "\n")

# Average treatment effect from causal forest (debiased)
ate <- average_treatment_effect(cf, target.sample = "all")
cat("\nATE estimate:", round(ate["estimate"]), "\n")
cat("95% CI: [",
    round(ate["estimate"] - 1.96 * ate["std.err"]), ",",
    round(ate["estimate"] + 1.96 * ate["std.err"]), "]\n")


## ── Task 1a: Visualisations ───────────────────────────────────

df_plot <- data.frame(
  cate    = cate,
  cate_se = cate_se,
  income  = pension$inc,
  age     = pension$age,
  educ    = pension$educ,
  pira    = factor(pension$pira, labels = c("No IRA", "Has IRA")),
  hown    = factor(pension$hown, labels = c("Renter", "Homeowner"))
)

# 1. Distribution of CATE estimates
p1 <- ggplot(df_plot, aes(x = cate)) +
  geom_histogram(bins = 60, fill = "#2C7BB6", color = "white", alpha = 0.85) +
  geom_vline(xintercept = mean(cate), linetype = "dashed", color = "firebrick", linewidth = 0.8) +
  annotate("text", x = mean(cate) + 2500, y = Inf, vjust = 1.5,
           label = paste0("ATE = $", format(round(mean(cate)), big.mark = ",")),
           color = "firebrick", size = 3.5) +
  labs(title = "Distribution of Individual Treatment Effect Estimates",
       subtitle = "Causal Forest (2000 trees, out-of-bag)",
       x = "Estimated CATE (USD)", y = "Count") +
  theme_minimal(base_size = 12)

# 2. CATE vs Income (main confounding variable)
p2 <- ggplot(df_plot, aes(x = income / 1000, y = cate)) +
  geom_point(alpha = 0.15, size = 0.8, color = "#2C7BB6") +
  geom_smooth(method = "loess", span = 0.4, color = "firebrick",
              linewidth = 1, se = TRUE, fill = "firebrick", alpha = 0.15) +
  labs(title = "CATE vs. Income",
       x = "Annual Income (thousands USD)",
       y = "Estimated CATE (USD)") +
  theme_minimal(base_size = 12)

# 3. CATE vs Age
p3 <- ggplot(df_plot, aes(x = age, y = cate)) +
  geom_point(alpha = 0.15, size = 0.8, color = "#4DAC26") +
  geom_smooth(method = "loess", span = 0.5, color = "darkgreen",
              linewidth = 1, se = TRUE, fill = "darkgreen", alpha = 0.15) +
  labs(title = "CATE vs. Age",
       x = "Age (years)", y = "Estimated CATE (USD)") +
  theme_minimal(base_size = 12)

# 4. Variable importance
vi <- variable_importance(cf)
vi_df <- data.frame(
  variable   = colnames(X),
  importance = as.numeric(vi)
) |> arrange(desc(importance))

p4 <- ggplot(vi_df, aes(x = reorder(variable, importance), y = importance)) +
  geom_col(fill = "#D7191C", alpha = 0.85) +
  coord_flip() +
  labs(title = "Variable Importance (Causal Forest)",
       x = NULL, y = "Importance") +
  theme_minimal(base_size = 12)

# Save combined plot
combined <- (p1 + p2) / (p3 + p4)
ggsave("task1_causal_forest.pdf", combined, width = 14, height = 10,
       path = "plots/")

cat("\nTask 1 plots saved: task1_causal_forest.pdf\n")

# Print variable importance table
cat("\n--- Variable Importance ---\n")
print(vi_df)


## ── Task 1b: Additional covariates beyond income ──────────────
cat("\n--- Task 1b: Is conditioning on extra variables a problem? ---\n")
cat(
  "No. The project states eligibility is exchangeable conditional on income.\n",
  "Conditioning on additional pre-treatment variables (age, educ, ...) can only\n",
  "help or leave confounding adjustment unchanged — they cannot introduce bias\n",
  "because they are not mediators or colliders on any income→eligibility path.\n",
  "Moreover, including them improves efficiency (lower residual variance in Y)\n",
  "and allows the causal forest to detect richer treatment effect heterogeneity.\n",
  sep = ""
)


## ============================================================
## TASK 2 — Subgroup ATE by CATE quartile
## ============================================================

# Create 4 subgroups based on CATE predictions (ntile = quantile-based)
groups <- ntile(cate, 4)

cat("\n--- Task 2: ATE per CATE quartile ---\n")
cat(sprintf("%-10s %8s %8s %10s %10s\n",
            "Quartile", "n", "ATE", "CI_low", "CI_high"))
cat(strrep("-", 50), "\n")

results_q <- lapply(1:4, function(q) {
  idx <- which(groups == q)
  est <- average_treatment_effect(cf, subset = idx)
  low <- est["estimate"] - 1.96 * est["std.err"]
  high <- est["estimate"] + 1.96 * est["std.err"]
  cat(sprintf("Q%-9d %8d %8.0f %10.0f %10.0f\n",
              q, length(idx), est["estimate"], low, high))
  data.frame(
    quartile = paste0("Q", q),
    n        = length(idx),
    ate      = est["estimate"],
    se       = est["std.err"],
    ci_low   = low,
    ci_high  = high,
    cate_mean = mean(cate[idx])
  )
})

df_q <- do.call(rbind, results_q)
rownames(df_q) <- NULL

# ── Plot: ATE per quartile with 95% CI ───────────────────────
p_subgroups <- ggplot(df_q, aes(x = quartile, y = ate)) +
  geom_col(aes(fill = quartile), alpha = 0.8, width = 0.6) +
  geom_errorbar(aes(ymin = ci_low, ymax = ci_high),
                width = 0.2, linewidth = 0.8, color = "black") +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey50") +
  scale_fill_brewer(palette = "RdYlBu", direction = 1, guide = "none") +
  scale_y_continuous(labels = scales::comma) +
  labs(
    title    = "Average Treatment Effect by CATE Quartile",
    subtitle = "Quartiles defined by causal forest predictions (Q1 = lowest, Q4 = highest)",
    x        = "CATE Quartile",
    y        = "ATE estimate (USD)",
    caption  = "Error bars: 95% confidence intervals"
  ) +
  theme_minimal(base_size = 13)

ggsave("task2_subgroup_ate.pdf", p_subgroups, width = 8, height = 6,
       path = "plots/")

cat("\nTask 2 plot saved: task2_subgroup_ate.pdf\n")


## ============================================================
## TASK 3 — Effect heterogeneity: sigma^2 = Var(E(Y1-Y0|L))
## ============================================================
#
# EIF of sigma^2 (given in the project):
#   phi_i = [tau(L) - ATE]^2 - sigma^2
#           + 2 * [tau(L) - ATE] * {A/P(A=1|L) - (1-A)/P(A=0|L)} * {Y - E(Y|A,L)}
#
# Debiased ML estimator: sigma^2_hat = mean(phi_i + sigma^2_hat)
#   => sigma^2_hat = mean{ [tau(L)-ATE]^2
#                          + 2*[tau(L)-ATE]*ipw*{Y - E(Y|A,L)} }
#
# SE: sd of individual influence functions / sqrt(n)

# ── Nuisance estimates from the causal forest ─────────────────
tau_bar <- mean(cate)        # ATE (mean of out-of-bag CATE predictions)
pi_hat  <- cf$W.hat          # P(A=1|L) — propensity score
m_hat   <- cf$Y.hat          # E(Y|L)   — outcome marginalised over A

# E(Y|A,L) via partial-linear approximation: m(L) + tau(L)*(A - pi(L))
mu_hat  <- m_hat + cate * (A - pi_hat)

# Residual: Y - E(Y|A,L)
resid_Y <- Y - mu_hat

# IPW component: A/pi - (1-A)/(1-pi)
ipw <- A / pi_hat - (1 - A) / (1 - pi_hat)

# ── EIF terms ─────────────────────────────────────────────────
term1 <- (cate - tau_bar)^2                        # variance of CATE predictions
term2 <- 2 * (cate - tau_bar) * ipw * resid_Y     # bias correction

eif_vals   <- term1 + term2                        # phi_i + sigma^2 (without the -sigma^2 shift)
sigma2_hat <- mean(eif_vals)                       # estimator

# Individual influence functions (centred) for SE
ic         <- eif_vals - sigma2_hat
se_sigma2  <- sd(ic) / sqrt(length(Y))

ci_low  <- sigma2_hat - 1.96 * se_sigma2
ci_high <- sigma2_hat + 1.96 * se_sigma2
z_stat  <- sigma2_hat / se_sigma2
p_val   <- 2 * pnorm(-abs(z_stat))

cat("\n--- Task 3: Variance of CATE (effect heterogeneity) ---\n")
cat(sprintf("Naive CATE variance (term1)  : %s USD^2\n",
            format(round(mean(term1)), big.mark = ",")))
cat(sprintf("Bias correction   (term2)    : %s USD^2\n",
            format(round(mean(term2)), big.mark = ",")))
cat(sprintf("sigma^2 estimate (debiased)  : %s USD^2\n",
            format(round(sigma2_hat), big.mark = ",")))
cat(sprintf("SE                           : %s USD^2\n",
            format(round(se_sigma2), big.mark = ",")))
cat(sprintf("95%% CI                       : [%s, %s] USD^2\n",
            format(round(ci_low),  big.mark = ","),
            format(round(ci_high), big.mark = ",")))
cat(sprintf("z-statistic                  : %.3f\n", z_stat))
cat(sprintf("p-value (H0: sigma^2 = 0)    : %.3f\n", p_val))
cat("\nInterpretation:\n")
cat(
  "  The naive variance of CATE predictions ($7,399^2 ~ $54.7M) is largely\n",
  "  estimation noise. The EIF bias-correction term (-$86.9M) removes this\n",
  "  noise, yielding a debiased estimate of -$32.2M — negative but statistically\n",
  "  indistinguishable from zero (95% CI includes 0, p = 0.39).\n",
  "  Conclusion: no statistically significant evidence of true treatment\n",
  "  effect heterogeneity beyond estimation noise.\n",
  sep = ""
)

# ── Decomposition plot: term1 vs term2 ────────────────────────
df_eif <- data.frame(
  cate_centered = cate - tau_bar,
  term1 = term1,
  term2 = term2,
  eif   = eif_vals
)

p_eif1 <- ggplot(df_eif, aes(x = cate_centered / 1000, y = eif / 1e6)) +
  geom_point(alpha = 0.1, size = 0.6, color = "#2C7BB6") +
  geom_hline(yintercept = sigma2_hat / 1e6, color = "firebrick",
             linetype = "dashed", linewidth = 0.8) +
  annotate("text", x = Inf, y = sigma2_hat / 1e6, hjust = 1.1, vjust = -0.5,
           label = sprintf("sigma^2 = %s", format(round(sigma2_hat), big.mark = ",")),
           color = "firebrick", size = 3.5) +
  labs(title = "Individual EIF contributions to sigma^2",
       x = "CATE - ATE (thousands USD)",
       y = "EIF value (millions USD^2)") +
  theme_minimal(base_size = 12)

p_eif2 <- ggplot(df_eif, aes(x = cate_centered / 1000)) +
  geom_line(aes(y = term1 / 1e6, color = "Variance term"), linewidth = 0.8) +
  geom_line(aes(y = (term1 + term2) / 1e6, color = "After bias correction"),
            linewidth = 0.8, linetype = "dashed") +
  scale_color_manual(values = c("Variance term" = "#2C7BB6",
                                "After bias correction" = "firebrick")) +
  labs(title = "EIF decomposition",
       x = "CATE - ATE (thousands USD)",
       y = "Contribution (millions USD^2)",
       color = NULL) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom")

combined_eif <- p_eif1 + p_eif2
ggsave("task3_heterogeneity.pdf", combined_eif, width = 12, height = 5,
       path = "plots/")

cat("\nTask 3 plot saved: task3_heterogeneity.pdf\n")


## ============================================================
## TASK 4 — CATE conditional on income only (orthogonal learner)
## ============================================================
#
# Goal: estimate ψ(income) = E(Y¹-Y⁰ | income)
# Method: R-learner with varying-coefficient GAM
#   - Nuisance (Ŷ, Â) fitted on ALL 9 covariates (5-fold cross-fitting)
#   - CATE modelled as smooth function of income only
#
# Model: Y_tilde = ψ(income) × A_tilde + ε
#   where Y_tilde = Y - E(Y|L),  A_tilde = A - P(A=1|L)

library(mgcv)
library(randomForest)

# ── 5-fold cross-fitting for nuisance ─────────────────────────
set.seed(42)
n_obs   <- length(Y)
fold_id <- sample(rep(1:5, length.out = n_obs))

Y_hat_t4 <- numeric(n_obs)
A_hat_t4 <- numeric(n_obs)

cat("\nTask 4: fitting nuisance models (5-fold CV)...\n")
for (k in 1:5) {
  tr <- fold_id != k
  te <- fold_id == k

  # Outcome: E(Y | all X)
  rf_y <- randomForest(x = X[tr, ], y = Y[tr], ntree = 500, importance = FALSE)
  Y_hat_t4[te] <- predict(rf_y, newdata = X[te, ])

  # Propensity: P(A=1 | all X)
  rf_a <- randomForest(x = X[tr, ], y = factor(A[tr]), ntree = 500, importance = FALSE)
  A_hat_t4[te] <- predict(rf_a, newdata = X[te, ], type = "prob")[, "1"]

  cat(sprintf("  fold %d done\n", k))
}

# Residuals (orthogonalised)
Y_tilde <- Y - Y_hat_t4
A_tilde <- A - A_hat_t4
inc     <- pension$inc

cat(sprintf("  mean(Y_tilde) = %.1f  |  sd(A_tilde) = %.3f\n",
            mean(Y_tilde), sd(A_tilde)))

# ── Varying-coefficient GAM: Y_tilde = β·A_tilde + f(inc)·A_tilde ──
# - A_tilde as parametric term captures the mean CATE (constant part)
# - s(inc, by=A_tilde) captures how CATE varies with income (centred smooth)
# - CATE(inc) = β + f(inc)
df_t4 <- data.frame(Y_tilde = Y_tilde, A_tilde = A_tilde, inc = inc)

vc_gam <- gam(
  Y_tilde ~ A_tilde + s(inc, by = A_tilde, k = 20),
  data   = df_t4,
  method = "REML"
)

cat("\n--- Task 4: GAM summary ---\n")
cat(sprintf("  Parametric coef (A_tilde): %.0f\n", coef(vc_gam)["A_tilde"]))
cat(sprintf("  Smooth edf s(inc):         %.2f\n",
            summary(vc_gam)$edf))
cat(sprintf("  Deviance explained:        %.1f%%\n",
            summary(vc_gam)$dev.expl * 100))

# ── Predict on income grid ────────────────────────────────────
inc_lo   <- quantile(inc, 0.02)
inc_hi   <- quantile(inc, 0.98)
inc_grid <- seq(inc_lo, inc_hi, length.out = 300)

# CATE(inc) = predict with A_tilde=1 (gives β + intercept + f(inc))
#           ─ predict with A_tilde=0 (gives intercept only)
# The difference isolates β + f(inc)
pred1 <- predict(vc_gam, newdata = data.frame(inc = inc_grid, A_tilde = 1),
                 se.fit = TRUE)
pred0 <- predict(vc_gam, newdata = data.frame(inc = inc_grid, A_tilde = 0),
                 se.fit = TRUE)

cate_inc <- pred1$fit - pred0$fit
se_inc   <- sqrt(pred1$se.fit^2 + pred0$se.fit^2)

df_pred_t4 <- data.frame(
  inc     = inc_grid,
  cate    = cate_inc,
  ci_low  = cate_inc - 1.96 * se_inc,
  ci_high = cate_inc + 1.96 * se_inc
)

cat(sprintf("\n  CATE(income) range: $%s to $%s\n",
            format(round(min(cate_inc)), big.mark = ","),
            format(round(max(cate_inc)), big.mark = ",")))

# ── Plot: CATE vs income ──────────────────────────────────────

# Add income density as rug for context
p_t4 <- ggplot(df_pred_t4, aes(x = inc / 1000)) +
  geom_ribbon(aes(ymin = ci_low, ymax = ci_high),
              fill = "#2C7BB6", alpha = 0.20) +
  geom_line(aes(y = cate), color = "#2C7BB6", linewidth = 1.2) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey40") +
  geom_rug(data = data.frame(inc = inc[sample(n_obs, 500)]),
           aes(x = inc / 1000, y = NULL),
           alpha = 0.3, sides = "b", length = unit(0.015, "npc")) +
  scale_y_continuous(labels = scales::comma) +
  labs(
    title    = "Effect of 401(k) Eligibility on Net Financial Assets vs. Income",
    subtitle = "R-learner · GAM smooth · nuisance on all 9 covariates · 5-fold cross-fitting",
    x        = "Annual Income (thousands USD)",
    y        = "Estimated effect (USD)",
    caption  = "Shaded band: pointwise 95% CI  |  Rug: random sample of observed incomes"
  ) +
  theme_minimal(base_size = 13)

ggsave("task4_cate_income.pdf", p_t4, width = 9, height = 6,
       path = "plots/")

cat("Task 4 plot saved: task4_cate_income.pdf\n")

# ── Task 4b: Assumptions vs causal forest ────────────────────
cat("\n--- Task 4b: Assumptions of the orthogonal learner vs causal forest ---\n")
cat(
  "  The R-learner with GAM makes one key additional assumption:\n",
  "  ψ(L) = ψ(income) — the CATE depends ONLY on income, not on age,\n",
  "  education, family size, etc. This is a strong dimensionality-reduction\n",
  "  assumption not made by the causal forest.\n\n",
  "  The causal forest estimates ψ(L) as a function of all 9 covariates\n",
  "  without restricting its form, at the cost of higher variance.\n\n",
  "  The R-learner also relies on the partial-linear structure:\n",
  "  E(Y|A,L) ≈ E(Y|L) + ψ(income)×(A − E(A|L)).\n",
  "  If ψ truly varies with other covariates (e.g. age), this model\n",
  "  gives a weighted average of the true ψ(L), not ψ(income).\n",
  sep = ""
)

## ============================================================
## QUALITY CHECKS
## ============================================================

cat("\n--- Quality checks ---\n")

# Propensity score stability
cat(sprintf("Propensity score range : [%.3f, %.3f]\n", min(pi_hat), max(pi_hat)))
cat(sprintf("Obs with pi < 0.05     : %d\n", sum(pi_hat < 0.05)))
cat(sprintf("Obs with pi > 0.95     : %d\n", sum(pi_hat > 0.95)))

# Extreme influence functions
ic_sd <- sd(ic)
cat(sprintf("Max |IF|               : %.0f\n", max(abs(ic))))
cat(sprintf("Obs with |IF| > 3 SD   : %d (%.1f%%)\n",
            sum(abs(ic) > 3 * ic_sd),
            100 * mean(abs(ic) > 3 * ic_sd)))

## ── Save all results for the report ──────────────────────────
save(
  # Task 1
  ate, cate, cate_se, vi_df,
  # Task 2
  df_q,
  # Task 3
  sigma2_hat, se_sigma2, ci_low, ci_high, z_stat, p_val,
  term1, term2,
  # Task 4
  df_pred_t4, vc_gam,
  pi_hat,
  file = "results/results.RData"
)
cat("\nAll results saved to results.RData\n")
