# Generate synthetic t-test fixtures with Rscript --vanilla tests/reference_seed_tests.R
# https://stat.ethz.ch/R-manual/R-devel/library/stats/html/t.test.html
a <- c(.83, .71, .76, .62, .865)
b <- c(.64, .70, .645, .59, .78)
row <- function(z) data.frame(
    t_stat = unname(z$statistic), p_value = z$p.value,
    ci95_low = z$conf.int[1], ci95_high = z$conf.int[2],
    R = as.character(getRversion())
)
out <- rbind(row(t.test(a, b, paired = TRUE)), row(t.test(a, c(b, .68))))
write.table(out, "tests/seed_reference.tsv", sep = "\t", quote = FALSE, row.names = FALSE)
