# One run on the toy data. c_target = R_c = 0.8 gives a small target set (k = 8).
run_once <- function(data, dir, ...) {
  args <- utils::modifyList(
    list(data = data, data_name = "toy", model = "tfidf", embed_dir = dir,
         n_irrelevant_test_records = 50, c_target = 0.8, R_c = 0.8, seed = 1),
    list(...)
  )
  suppressMessages(do.call(TargetscreenR:::.generate_prioritized_data, args))
}

test_that("records are ranked and flagged", {
  toy <- make_screening_data()
  dir <- local_embeddings(toy, "toy")

  res <- run_once(toy, dir)

  expect_equal(res$row_number, seq_len(nrow(res)))
  expect_false(is.unsorted(rev(res$priority_score)))
  expect_false(anyDuplicated(res$eppi_id) > 0)
  expect_gt(sum(res$is_target), 0)
  # The target set is drawn from records included by AI and humans that are not seeds
  expect_true(all(res$eppi_id[res$is_target == 1] %in% 21:60))
  # All AI-excluded records outside the test set are ranked
  expect_equal(sum(res$decision_binary == 0), 120 - 50)
  expect_equal(attr(res, "total_records"), 200)
  expect_equal(attr(res, "total_true_relevant"), 20)
})

test_that("workload saved adds up", {
  toy <- make_screening_data()
  dir <- local_embeddings(toy, "toy")

  res <- run_once(toy, dir)
  info <- attr(res, "screen_decisions_info")
  last_target <- max(res$row_number[res$is_target == 1])

  expect_equal(info$total_decisions, 400)
  expect_equal(info$test_decisions, 100)
  # Golden route: two humans screen all of A+, then the ranked non-targets down to the last target.
  # A+ is the 40 "both" and 20 "ai_only" records (the 20 finally included studies are seeds).
  expect_equal(info$after_ai_decisions, 2 * 60)
  expect_equal(info$among_target_decisions, 2 * sum(res$is_target[seq_len(last_target)] != 1))
  expect_equal(
    info$workload_saved,
    (info$total_decisions - info$test_decisions - info$after_ai_decisions -
       info$among_target_decisions) / info$total_decisions
  )
})

test_that("the fully automated route only counts the test set and the ranked list", {
  toy <- make_screening_data()
  dir <- local_embeddings(toy, "toy")

  res <- run_once(toy, dir, included_var = "decision_binary")
  info <- attr(res, "screen_decisions_info")
  last_target <- max(res$row_number[res$is_target == 1])

  expect_equal(info$after_ai_decisions, 0)
  # The targets have not been screened before, so they count too
  expect_equal(info$among_target_decisions, 2 * last_target)
  expect_equal(info$workload_saved, (400 - 100 - 2 * last_target) / 400)
})

test_that("the same seed gives the same result", {
  toy <- make_screening_data()
  dir <- local_embeddings(toy, "toy")
  columns <- c("eppi_id", "priority_score", "is_target")

  expect_equal(run_once(toy, dir)[columns], run_once(toy, dir)[columns])
})

test_that("every classifier choice runs", {
  toy <- make_screening_data()
  dir <- local_embeddings(toy, "toy")
  models <- c("Ridge" = 0, "Elastic Net" = 0.5, "LASSO" = 1, "Random Forest" = 2)

  for (name in names(models)) {
    res <- suppressWarnings(run_once(toy, dir, alpha = models[[name]]))
    expect_equal(attr(res, "info_dat")$train_model, name)
    expect_true(all(res$priority_score >= 0 & res$priority_score <= 1))
  }
})

test_that("studies the AI really missed are ranked, not used as seeds", {
  toy <- make_screening_data()
  toy$decision_binary[1:3] <- 0
  dir <- local_embeddings(toy, "toy")

  res <- run_once(toy, dir)

  expect_setequal(res$eppi_id[res$is_ai_missed == 1], 1:3)
  expect_false(any(res$eppi_id %in% 4:20)) # the other finally included studies are training seeds
})

test_that("held-out seeds and AI-missed studies are ranked and flagged", {
  toy <- make_screening_data()
  dir <- local_embeddings(toy, "toy")

  res <- run_once(toy, dir, ai_miss_pct = 0.25, seed_train_pct = 0.6)

  # 5 of 20 are missed by the AI. 15 are seeds, of which 9 train and 6 are held out.
  expect_equal(sum(res$is_ai_missed), 5)
  expect_equal(sum(res$is_seed), 6)
  expect_true(all(res$decision_binary[res$is_ai_missed == 1] == 0))
})

test_that("it runs without seed studies and without human_code", {
  toy <- make_screening_data()
  dir <- local_embeddings(toy, "toy")

  expect_equal(sum(run_once(toy, dir, seed_pct = 0)$is_seed), 0)

  no_humans <- toy[names(toy) != "human_code"]
  res <- run_once(no_humans, dir, included_var = "decision_binary")
  expect_gt(sum(res$is_target), 0)
})

test_that("training records are not ranked or counted", {
  toy <- make_screening_data()
  toy$training <- as.integer(toy$eppi_id %in% 196:200)
  dir <- local_embeddings(toy, "toy")

  res <- run_once(toy, dir)

  expect_false(any(res$eppi_id %in% 196:200))
  expect_equal(attr(res, "total_records"), 195)
  expect_equal(attr(res, "info_dat")$n_training_records, 5)

  toy$training <- as.integer(toy$eppi_id == 1) # a finally included study
  expect_error(run_once(toy, dir), "must not be relevant")
})

test_that("missing decisions are rejected, except in training records", {
  toy <- make_screening_data()
  dir <- local_embeddings(toy, "toy")

  no_final <- toy
  no_final$included_final[181:190] <- NA
  expect_error(run_once(no_final, dir), "10 records have a missing value \\(NA\\) in `included_final`")

  no_decision <- toy
  no_decision$decision_binary[191:195] <- NA
  expect_error(run_once(no_decision, dir), "5 records have a missing value \\(NA\\) in `decision_binary`")

  no_human <- toy
  no_human$human_code[196:197] <- NA
  expect_error(run_once(no_human, dir), "2 records have a missing value \\(NA\\) in `human_code`")
  # Also checked in the fully automated route, where human_code picks the irrelevant test set
  expect_error(run_once(no_human, dir, included_var = "decision_binary"), "`human_code`")

  training <- toy
  training$training <- as.integer(training$eppi_id %in% 196:200)
  training$decision_binary[196:200] <- NA
  training$included_final[196:200] <- NA
  training$human_code[196:200] <- NA
  expect_equal(attr(run_once(training, dir), "total_records"), 195)
})

test_that("values other than 1 and 0 are rejected", {
  toy <- make_screening_data()
  dir <- local_embeddings(toy, "toy")

  for (col in c("included_final", "decision_binary", "human_code")) {
    bad <- toy
    bad[[col]][191:193] <- 2
    expect_error(
      run_once(bad, dir),
      paste0("3 records have a value other than 1 or 0 in `", col, "` \\(e.g. 2\\)")
    )
  }

  text <- toy
  text$decision_binary[191] <- "yes" # makes the whole column text
  expect_error(run_once(text, dir), "e.g. yes")

  # TRUE and FALSE mean 1 and 0
  logical_columns <- toy
  logical_columns$decision_binary <- toy$decision_binary == 1
  logical_columns$human_code <- toy$human_code == 1
  expect_equal(run_once(logical_columns, dir)$eppi_id, run_once(toy, dir)$eppi_id)
})

test_that("bad arguments are rejected", {
  toy <- make_screening_data()
  dir <- withr::local_tempdir() # the checks come before any embedding is needed

  expect_error(run_once(as.matrix(toy), dir), "must be a data frame")
  expect_error(run_once(toy, dir, id_col = c("a", "b")), "single column name")
  expect_error(run_once(toy[names(toy) != "included_final"], dir), "must contain columns")
  expect_error(run_once(toy, dir, included_var = "nope"), "name of a column")
  expect_error(run_once(toy, dir, data_name = "toy[1, ]"), "plain variable name")
  expect_error(run_once(toy, dir, model = c("a", "b")), "`model`")
  expect_error(run_once(toy, dir, n_irrelevant_test_records = 0), "positive number")
  expect_error(run_once(toy, dir, c_target = 1), "c_target")
  expect_error(run_once(toy, dir, R_c = 0), "R_c")
  expect_error(run_once(toy, dir, alpha = 1.5), "alpha")
  expect_error(run_once(toy, dir, ai_miss_pct = -1), "ai_miss_pct")
  expect_error(run_once(toy, dir, seed_pct = 2), "seed_pct")
  expect_error(run_once(toy, dir, seed_train_pct = 2), "seed_train_pct")
  expect_error(run_once(toy, 1), "embed_dir")
  expect_error(run_once(toy, dir, seed = "a"), "`seed`")
  expect_length(list.files(dir), 0)
})

test_that("impossible designs give clear errors", {
  toy <- make_screening_data()
  dir <- local_embeddings(toy, "toy")

  expect_error(run_once(toy, dir, n_irrelevant_test_records = 500), "Lower n_irrelevant_test_records")
  expect_error(run_once(toy, dir, seed_train_pct = 0), "Training needs at least 1")

  no_target <- toy
  no_target$human_and_ai_in <- 0
  expect_error(run_once(no_target, dir), "no target set can be drawn")

  more_records <- rbind(toy, transform(toy[200, ], eppi_id = 999))
  expect_error(run_once(more_records, dir), "have no embedding")
})
