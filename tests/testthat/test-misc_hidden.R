test_that(".se is the standard error of the mean", {
  expect_equal(TargetscreenR:::.se(c(1, 2, 3, 4), 4), sd(1:4) / 2)
  expect_identical(TargetscreenR:::.se(1, 1), NA_real_)
})

test_that(".summarise_run uses the last target row", {
  res <- data.frame(
    row_number      = 1:10,
    is_target       = c(0, 1, 0, 0, 1, 0, 0, 0, 0, 0),
    # Row 8 is a finally included study after the stop that the AI excluded: missed.
    # Rows 9 (AI included) and 10 (seed) are after the stop too, but count as found.
    included_final  = c(1, 0, 0, 0, 0, 0, 0, 1, 1, 1),
    decision_binary = c(0, 0, 0, 0, 0, 0, 0, 0, 1, 0),
    is_seed         = c(0, 0, 0, 0, 0, 0, 0, 0, 0, 1)
  )
  attr(res, "screen_decisions_info") <- data.frame(workload_saved = 0.4)
  attr(res, "total_true_relevant") <- 8 # 4 in the ranked list and 4 outside it (training seeds)

  expect_equal(
    TargetscreenR:::.summarise_run(res),
    list(workload_saved = 0.4, pct_needed_to_find_target = 0.5, n_missed = 1, recall = 0.875)
  )

  # Without finally included studies there is no recall
  attr(res, "total_true_relevant") <- 0
  expect_named(TargetscreenR:::.summarise_run(res), c("workload_saved", "pct_needed_to_find_target"))
})

test_that(".load_embeddings reads the file, also for model names with a slash", {
  dir <- withr::local_tempdir()
  clear_embedding_cache()
  withr::defer(clear_embedding_cache())
  emb <- matrix(1:4, 2)
  saveRDS(emb, file.path(dir, "toy_org--model.rds"))

  expect_equal(TargetscreenR:::.load_embeddings("toy", "org/model", dir), emb)

  # The second call comes from the cache, so the file is not read again
  local_mocked_bindings(readRDS = function(...) stop("read again"), .package = "base")
  expect_equal(TargetscreenR:::.load_embeddings("toy", "org/model", dir), emb)
})

test_that(".load_embeddings reads a replaced file again", {
  dir <- withr::local_tempdir()
  clear_embedding_cache()
  withr::defer(clear_embedding_cache())
  path <- file.path(dir, "toy_tfidf.rds")
  saveRDS(matrix(1), path)
  TargetscreenR:::.load_embeddings("toy", "tfidf", dir)

  saveRDS(matrix(2), path)
  Sys.setFileTime(path, Sys.time() + 10) # make sure the modification time differs

  expect_equal(TargetscreenR:::.load_embeddings("toy", "tfidf", dir), matrix(2))

  unlink(path)
  expect_error(TargetscreenR:::.load_embeddings("toy", "tfidf", dir), "Run embed_corpus")
})

test_that(".load_embeddings does not reuse the cache for another folder", {
  a <- withr::local_tempdir()
  b <- withr::local_tempdir()
  clear_embedding_cache()
  withr::defer(clear_embedding_cache())
  saveRDS(matrix(1), file.path(a, "toy_tfidf.rds"))
  saveRDS(matrix(2), file.path(b, "toy_tfidf.rds"))

  TargetscreenR:::.load_embeddings("toy", "tfidf", a)

  expect_equal(TargetscreenR:::.load_embeddings("toy", "tfidf", b), matrix(2))

  # The same relative folder in another working directory is another folder
  withr::with_dir(a, expect_equal(TargetscreenR:::.load_embeddings("toy", "tfidf", "."), matrix(1)))
  withr::with_dir(b, expect_equal(TargetscreenR:::.load_embeddings("toy", "tfidf", "."), matrix(2)))
})

test_that(".load_embeddings fails clearly when there is no file", {
  clear_embedding_cache()

  expect_error(
    TargetscreenR:::.load_embeddings("nothing", "tfidf", withr::local_tempdir()),
    "Run embed_corpus"
  )
})

test_that(".find_python returns a Python that can import sentence_transformers", {
  # A fake "python" that always succeeds. RETICULATE_PYTHON is checked first.
  windows <- .Platform$OS.type == "windows"
  fake <- withr::local_tempfile(fileext = if (windows) ".bat" else ".sh")
  writeLines(if (windows) "@exit /b 0" else c("#!/bin/sh", "exit 0"), fake)
  Sys.chmod(fake, "755")
  withr::local_envvar(RETICULATE_PYTHON = fake)
  local_mocked_bindings(conda_list = function(...) stop("no conda"), .package = "reticulate")

  expect_equal(TargetscreenR:::.find_python(), normalizePath(fake, winslash = "/"))
})
