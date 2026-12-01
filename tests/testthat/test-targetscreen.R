run_targetscreen <- function(toy, dir, ...) {
  suppressMessages(
    targetscreen(toy, model = "tfidf", embed_dir = dir, n_irrelevant_test_records = 50,
                 c_target = 0.8, R_c = 0.8, ...)
  )
}

test_that("the summary, iterations and best runs fit together", {
  toy <- make_screening_data()
  dir <- local_embeddings(toy, "toy")

  res <- run_targetscreen(toy, dir, iterations = 10, seed = 5, keep_pct = 0.2)

  expect_named(res, c("summary", "iterations", "best_seeds", "best"))
  expect_equal(res$summary$data_name, "toy")
  expect_equal(res$summary$n_sim, 10)
  expect_equal(res$summary$n_kept, 2)
  expect_equal(nrow(res$iterations), 10)
  expect_equal(sort(res$iterations$seed), 6:15) # iteration i uses seed + i
  expect_false(is.unsorted(rev(res$iterations$workload_saved)))
  expect_equal(res$iterations$kept, rep(c(TRUE, FALSE), c(2, 8)))
  expect_equal(res$best_seeds, res$iterations$seed[1:2])
  expect_equal(names(res$best), as.character(res$best_seeds))
  # The iterations table is rounded to 3 decimals, the summary is not
  expect_equal(res$summary$wl_mean, mean(res$iterations$workload_saved), tolerance = 0.001)
})

test_that("recall covers all finally included studies", {
  toy <- make_screening_data()
  toy$decision_binary[1:10] <- 0 # the AI missed 10 of the 20 finally included studies
  dir <- local_embeddings(toy, "toy")

  res <- run_targetscreen(toy, dir, iterations = 5, seed = 1)

  expect_equal(res$iterations$recall, round(1 - res$iterations$n_missed / 20, 3))
  expect_true(all(res$iterations$n_missed <= 10))
  expect_equal(res$summary$recall_mean, mean(res$iterations$recall), tolerance = 0.001)
  expect_equal(res$summary$reliability, mean(res$iterations$recall >= 0.8))

  # The 10 AI-missed studies are ranked, not used as seeds
  expect_equal(sum(res$best[[1]]$is_ai_missed), 10)

  # ai_miss_pct = 1 makes the AI miss all 20
  all_missed <- run_targetscreen(toy, dir, iterations = 2, seed = 1, ai_miss_pct = 1)
  expect_equal(sum(all_missed$best[[1]]$is_ai_missed), 20)
  expect_equal(all_missed$summary$ai_miss_pct, 1)
})

test_that("there is no recall without finally included studies", {
  toy <- make_screening_data()
  toy$included_final <- 0
  dir <- local_embeddings(toy, "toy")

  res <- run_targetscreen(toy, dir, iterations = 2, seed = 1)

  expect_false(any(c("recall_mean", "reliability") %in% names(res$summary)))
  expect_false(any(c("n_missed", "recall") %in% names(res$iterations)))
  expect_length(res$best, 1)
})

test_that("more iterations leave the earlier ones unchanged", {
  toy <- make_screening_data()
  dir <- local_embeddings(toy, "toy")
  by_iteration <- function(n) {
    res <- run_targetscreen(toy, dir, iterations = n, seed = 5)$iterations
    res <- res[order(res$iteration), c("iteration", "seed", "workload_saved")]
    as.data.frame(res, row.names = NULL)
  }

  expect_equal(by_iteration(6)[1:3, ], by_iteration(3), ignore_attr = "row.names")
})

test_that("at least one run is kept, and one iteration has no standard error", {
  toy <- make_screening_data()
  dir <- local_embeddings(toy, "toy")

  res <- run_targetscreen(toy, dir, iterations = 1, seed = 1, keep_pct = 0.01)

  expect_length(res$best, 1)
  expect_identical(res$summary$wl_se, NA_real_)
})

test_that("embeddings are created when they are missing", {
  toy <- make_screening_data()
  dir <- withr::local_tempdir()
  clear_embedding_cache()
  withr::defer(clear_embedding_cache())

  utils::capture.output(run_targetscreen(toy, dir, iterations = 1, seed = 1))

  expect_true(file.exists(file.path(dir, "toy_tfidf.rds")))
})

test_that("no seed gives a warning and uses 123", {
  toy <- make_screening_data()
  dir <- local_embeddings(toy, "toy")

  expect_warning(res <- run_targetscreen(toy, dir, iterations = 2), "123")
  expect_equal(sort(res$iterations$seed), c(124, 125))
})

test_that("bad arguments are rejected", {
  toy <- make_screening_data()

  expect_error(targetscreen(toy, seed = "a"), "`seed`")
  expect_error(targetscreen(toy, seed = 1, iterations = 0), "`iterations`")
  expect_error(targetscreen(toy, seed = 1, keep_pct = 0), "`keep_pct`")
  expect_error(targetscreen(toy, seed = 1, keep_pct = 2), "`keep_pct`")
})
