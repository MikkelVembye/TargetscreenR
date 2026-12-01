records <- data.frame(record_id = 1:100, relevant = rep(c(1, 0), c(40, 60)))

test_that("k follows the Hou & Tipton formula", {
  suppressMessages(res <- sample_target(records, relevant_col = "relevant", c_target = 0.90, R_c = 0.95))

  expect_equal(res$k, 29) # the example in the README
  expect_equal(nrow(res$target_set), 29)
  expect_length(res$target_ids, 29)
  expect_equal(res$reliability_guarantee, 1 - 0.90^29)
  expect_gte(res$reliability_guarantee, 0.95)
})

test_that("only relevant records are drawn", {
  suppressMessages(res <- sample_target(records, relevant_col = "relevant", c_target = 0.90, R_c = 0.95))

  expect_true(all(res$target_set$relevant == 1))
  expect_true(all(res$target_ids %in% 1:40))
  expect_equal(res$target_ids, res$target_set$record_id)
})

test_that("the same seed gives the same target set", {
  draw <- function(seed) {
    suppressMessages(
      sample_target(records, relevant_col = "relevant", c_target = 0.90, R_c = 0.95, seed = seed)
    )$target_ids
  }

  expect_equal(draw(1), draw(1))
  expect_false(identical(draw(1), draw(2)))
})

test_that("no seed gives a warning", {
  suppressMessages(
    expect_warning(
      sample_target(records, relevant_col = "relevant", c_target = 0.90, R_c = 0.95, seed = NULL),
      "No seed provided"
    )
  )
})

test_that("a missing argument gives an error, not NULL", {
  expect_error(sample_target(records), "Provide `relevant_col`")
  expect_error(sample_target(records, c_target = 0.9, R_c = 0.95), "Provide `relevant_col`")
})

test_that("bad input is rejected", {
  expect_error(
    sample_target(records, relevant_col = "relevant", c_target = 0.9, R_c = 0.95, id_col = "nope"),
    "was not found"
  )
  expect_error(sample_target(records, relevant_col = "relevant", c_target = 0.9), "c_target")
  expect_error(
    sample_target(records[1:10, ], relevant_col = "relevant", c_target = 0.9, R_c = 0.95),
    "Only 10 relevant records"
  )
})
