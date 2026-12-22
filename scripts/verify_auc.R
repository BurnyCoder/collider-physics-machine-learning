# Rebuild AUCs and conditional placement variances in a separate implementation.
# Run Rscript --vanilla scripts/verify_auc.R tmp/auc after scripts/audit_conditional.py
# https://cran.r-project.org/package=pROC and https://pubmed.ncbi.nlm.nih.gov/3203132/
suppressPackageStartupMessages(library(pROC))
folder <- commandArgs(trailingOnly = TRUE)[1]

# Fix direction explicitly. Automatic reversal would hide failed controls.
measure <- function(rows, keys) {
  curves <- lapply(rows[keys], function(score) {
    roc(rows$target, score, levels = c(0, 1), direction = "<", quiet = TRUE)
  })
  a <- vapply(curves, function(x) as.numeric(auc(x)), numeric(1))
  v <- vapply(curves, function(x) as.numeric(var(x, method = "delong")), numeric(1))
  if (all(c("M2v3", "B2") %in% keys)) {
    a["difference"] <- a["M2v3"] - a["B2"]
    shared <- cov(curves$M2v3, curves$B2, method = "delong")
    v["difference"] <- v["M2v3"] + v["B2"] - 2 * as.numeric(shared)
  }
  cbind(auc = a, variance = v)
}

verify <- function(task) {
  x <- read.delim(file.path(folder, paste0(task, ".tsv")))
  expected <- read.delim(file.path(folder, paste0(task, "-expected.tsv")))
  keys <- names(x)[-(1:3)]
  # Confirm the reference rankings and define strata without importing Python bin codes.
  m <- x$jet_mass
  n <- x$particles
  if (task == "top") {
    stopifnot(all(x$mass == m), all(x$count == n),
              max(abs(x$proximity + abs(m - 172.5))) < 1e-10)
  } else {
    stopifnot(all(x$negative_mass == -m), all(x$negative_count == -n))
  }
  bins <- list(mass = floor(m / 10), multiplicity = n,
               joint = interaction(floor(m / 10), floor(n / 5), drop = TRUE))
  results <- list()
  results[["all.pooled"]] <- measure(x, keys)
  for (name in names(bins)) {
    ids <- split(seq_len(nrow(x)), bins[[name]])
    valid <- Filter(function(i) {
      y <- x$target[i]
      min(sum(y == 1), sum(y == 0)) >= 50
    }, ids)
    included <- sort(unlist(valid, use.names = FALSE))
    results[[paste0(name, ".pooled")]] <- measure(x[included, ], keys)
    total <- sum(x$target[included])
    parts <- lapply(valid, function(i) {
      w <- sum(x$target[i]) / total
      sweep(measure(x[i, ], keys), 2, c(w, w^2), "*")
    })
    results[[paste0(name, ".adjusted")]] <- Reduce("+", parts)
  }
  stopifnot(sum(vapply(results, nrow, integer(1))) == nrow(expected))
  diff <- vapply(seq_len(nrow(expected)), function(i) {
    row <- expected[i, ]
    ref <- results[[paste(row$panel, row$type, sep = ".")]]
    abs(ref[row$key, ] - c(row$auc, row$variance))
  }, numeric(2))
  stopifnot(all(is.finite(diff)), max(diff) < 1e-10)
  data.frame(task = task, version = as.character(packageVersion("pROC")),
             estimates = ncol(diff), max_auc = max(diff[1, ]), max_variance = max(diff[2, ]))
}

report <- do.call(rbind, lapply(c("top", "qg_exp"), verify))
print(report)
write.table(report, file.path(folder, "verified.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
