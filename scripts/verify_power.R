# Reproduce the planned design illustration with R's exact, two-tail convention.
# https://stat.ethz.ch/R-manual/R-devel/library/stats/html/power.t.test.html
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
out <- data.frame()
for (n in c(3, 5)) {
  for (m in c(1, 6)) {
    check <- power.t.test(
      n = n, delta = NULL, sd = 1, sig.level = 0.05 / m, power = 0.8,
      type = "paired", alternative = "two.sided", strict = TRUE, tol = 1e-12
    )
    out <- rbind(out, data.frame(
      pairs = n, divisor = m, required = check$delta, R = as.character(getRversion())
    ))
  }
}
write.table(out, args[1], sep = "\t", quote = FALSE, row.names = FALSE)
