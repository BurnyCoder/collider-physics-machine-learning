# Rebuild the bins and check the exact expectation and covariance with coin.
# https://www.jstatsoft.org/article/view/v028i08 (Appendix A)
# https://cran.r-project.org/package=coin and https://cran.r-project.org/package=pROC
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
suppressPackageStartupMessages(library(coin))
d <- read.delim(file.path(args[[1]], "scores.tsv"), check.names = FALSE)
target <- read.delim(file.path(args[[1]], "expected.tsv"), stringsAsFactors = FALSE)
stopifnot(!anyDuplicated(d$indices), !anyNA(d), all(d$labels %in% c(0, 1)))
partitions <- list(global = factor(rep(1, nrow(d))), mass = factor(floor(d$mass / 10)),
                   count = factor(d$count),
                   joint = interaction(floor(d$mass / 10), d$count %/% 5, drop = TRUE))
models <- setdiff(names(d), c("indices", "count", "labels", "mass"))
stopifnot(setequal(models, target$model), setequal(names(partitions), target$scheme))
n1 <- sum(d$labels == 1L)
denominator <- n1 * as.double(nrow(d) - n1)
offset <- n1 * as.double(n1 + 1L) / 2

check <- function(model, scheme) {
    # Rank the full panel once. Feeding a rank-based test raw scores risks
    # reranking within blocks, which would change the pooled AUC estimand.
    r <- rank(d[[model]], ties.method = "average")
    b <- partitions[[scheme]]
    mixed <- ave(d$labels, b, FUN = function(x) any(x == 1) && any(x == 0)) == 1
    # coin requires size >= 2. Add every fixed positive rank back explicitly.
    fixed <- sum(r[!mixed & d$labels == 1])
    df <- data.frame(r = r[mixed], positive = as.numeric(d$labels[mixed]), bin = droplevels(b[mixed]))
    # These are linear statistics. We do not request asymptotics, a p-value or a resampling test.
    fit <- independence_test(r ~ positive | bin, data = df, distribution = "none")
    auc <- function(rank_sum) (as.numeric(rank_sum) + fixed - offset) / denominator
    measured <- as.numeric(pROC::auc(d$labels, d[[model]], levels = c(0, 1), direction = "<", quiet = TRUE))
    stopifnot(abs(measured - auc(statistic(fit, "linear"))) < 1e-12)
    estimate <- c(observed = measured, mean = auc(expectation(fit)),
                  sd = sqrt(as.numeric(covariance(fit))) / denominator)
    expect <- target[target$model == model & target$scheme == scheme, , drop = FALSE]
    stopifnot(nrow(expect) == 1)
    delta <- abs(estimate - unlist(expect[, names(estimate)]))
    stopifnot(max(delta) < 1e-12)
    data.frame(model, scheme, observed = measured, mean = estimate[["mean"]], sd = estimate[["sd"]],
               max_abs_error = max(delta))
}

options(digits = 17)
verified <- do.call(rbind, lapply(models, function(model) {
    do.call(rbind, lapply(names(partitions), function(scheme) check(model, scheme)))
}))
stopifnot(nrow(verified) == nrow(target))
verified$R <- as.character(getRversion())
for (pkg in c("coin", "libcoin", "pROC")) verified[[pkg]] <- as.character(packageVersion(pkg))
write.table(verified, "results/controls/rank_crosscheck.tsv", quote = FALSE, row.names = FALSE, sep = "\t")
print(colnames(verified))
print(c(comparisons = nrow(verified), max_absolute_discrepancy = max(verified$max_abs_error)))
