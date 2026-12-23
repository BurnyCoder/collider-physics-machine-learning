# Base R reference for every possible sign count when at most eight seeds contribute.
# https://stat.ethz.ch/R-manual/R-devel/library/stats/html/binom.test.html
# https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html
options(digits = 17)
one <- function(k, n) {
  if (n == 0) return(c(p = 1, lower = NA, upper = NA))
  b <- binom.test(k, n, p = 0.5, alternative = "two.sided", conf.level = .95)
  c(p = b$p.value, lower = b$conf.int[1], upper = b$conf.int[2])
}
grid <- expand.grid(negative = 0:8, nonzero = 0:8)
grid <- subset(grid, negative <= nonzero)
values <- t(mapply(one, grid$negative, grid$nonzero))
out <- cbind(grid, values)
# Rotate the two other members of the family to exercise ties and different ranks.
idx <- seq_len(nrow(out))
out$other1 <- out$p[(idx + 7) %% nrow(out) + 1]
out$other2 <- out$p[(idx + 23) %% nrow(out) + 1]
out$holm <- vapply(idx, function(i) {
  p.adjust(c(out$p[i], out$other1[i], out$other2[i]), method = "holm")[1]
}, numeric(1))
dir.create("tests/fixtures", recursive = TRUE, showWarnings = FALSE)
write.table(out, "tests/fixtures/factorial_sign.tsv", quote = FALSE, row.names = FALSE, sep = "\t")
# Once the matrix is complete, independently rederive the factorial contrasts and tests.
source <- "results/early_top/losses.tsv"
if (file.exists(source)) {
  a <- read.delim(source, colClasses = c("integer", "character", "numeric"))
  stopifnot(nrow(a) == 32, all(table(a$seed, a$code) == 1))
  effect <- function(block) {
    y <- setNames(block$nll, block$code)
    unname(c(
      mean(y[c("10", "11")]) - mean(y[c("00", "01")]),
      mean(y[c("01", "11")]) - mean(y[c("00", "10")]),
      sum(y[c("00", "11")]) - sum(y[c("01", "10")])
    ))
  }
  x <- sapply(split(a, a$seed), effect)
  rownames(x) <- c("C", "P", "CP")
  print(x)
  out <- t(apply(x, 1, function(v) c(mean = mean(v), sd = sd(v), median = median(v),
                                       negative = sum(v < 0), positive = sum(v > 0),
                                       one(sum(v < 0), sum(v != 0)))))
  print(cbind(out, holm = p.adjust(out[, "p"], method = "holm")))
}
