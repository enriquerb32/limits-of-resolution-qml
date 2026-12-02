# Compare the package's CR2 standard error and Bell-McCaffrey df with clubSandwich.
# Usage: Rscript tests/external/check_cr2_clubsandwich.R DIR   (DIR written by tests/external/cr2_fixture.py)
# For an intercept-only lm on z = N * psi, the CR2 SE of the intercept and the Satterthwaite df of clubSandwich
# (default working model: identity) must equal se_cr2 and df of qml_resolution.
suppressPackageStartupMessages({
  library(clubSandwich)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
expected <- fromJSON(file.path(dir, "expected.json"))
cat("clubSandwich", as.character(packageVersion("clubSandwich")), "\n")
tol <- 1e-8
failed <- FALSE
for (name in names(expected)) {
  dat <- read.csv(file.path(dir, paste0(name, ".csv")))
  fit <- lm(z ~ 1, data = dat)
  ct <- coef_test(fit, vcov = "CR2", cluster = dat$cluster, test = "Satterthwaite")
  df_col <- grep("^df", names(ct), value = TRUE)[1]
  se <- ct$SE[1]
  df <- ct[[df_col]][1]
  e <- expected[[name]]
  rel_se <- abs(se - e$se_cr2) / e$se_cr2
  rel_df <- abs(df - e$df) / e$df
  ok <- rel_se < tol && rel_df < tol
  cat(sprintf("%-16s n=%4d G=%2d  SE R=%.12g py=%.12g (rel %.1e)  df R=%.10g py=%.10g (rel %.1e)  %s\n",
              name, e$n, e$clusters, se, e$se_cr2, rel_se, df, e$df, rel_df, if (ok) "OK" else "MISMATCH"))
  if (!ok) failed <- TRUE
}
if (failed) quit(status = 1)
