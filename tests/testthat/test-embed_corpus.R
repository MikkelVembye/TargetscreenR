test_that("tfidf embeddings are saved with one row per record, named by id", {
  toy <- make_screening_data()
  dir <- withr::local_tempdir()

  utils::capture.output(path <- embed_corpus(toy, model = "tfidf", dir = dir))

  expect_equal(basename(path), "toy_tfidf.rds")
  emb <- readRDS(path)
  expect_true(is.matrix(emb))
  expect_equal(rownames(emb), as.character(toy$eppi_id))
  expect_true("anxiety" %in% colnames(emb))
  expect_false(anyNA(emb))
})

test_that("tfidf_max_terms limits the number of columns", {
  toy <- make_screening_data()
  dir <- withr::local_tempdir()

  utils::capture.output(path <- embed_corpus(toy, model = "tfidf", dir = dir, tfidf_max_terms = 5))

  expect_equal(ncol(readRDS(path)), 5)
})

test_that("other column names can be used", {
  toy <- make_screening_data()
  names(toy)[1:3] <- c("record_id", "Title", "Abstract")
  dir <- withr::local_tempdir()

  utils::capture.output(
    path <- embed_corpus(toy, model = "tfidf", dir = dir, id_col = "record_id",
                         title_col = "Title", abstract_col = "Abstract")
  )

  expect_equal(rownames(readRDS(path)), as.character(toy$record_id))
})

test_that("an existing file is not overwritten", {
  toy <- make_screening_data()
  dir <- withr::local_tempdir()
  path <- file.path(dir, "toy_tfidf.rds")
  saveRDS("old", path)

  expect_message(result <- embed_corpus(toy, model = "tfidf", dir = dir), "already exist")

  expect_equal(result, path)
  expect_equal(readRDS(path), "old")
})

test_that("the folder is created if it is missing", {
  toy <- make_screening_data()
  dir <- file.path(withr::local_tempdir(), "a", "b")

  utils::capture.output(path <- embed_corpus(toy, model = "tfidf", dir = dir))

  expect_true(file.exists(path))
})

test_that("without a folder it warns and saves in the working directory", {
  toy <- make_screening_data()
  dir <- withr::local_tempdir()
  withr::local_dir(dir)

  utils::capture.output(
    expect_warning(path <- embed_corpus(toy, model = "tfidf"), "No directory provided")
  )

  expect_true(file.exists(file.path(dir, basename(path))))
})

test_that("bad input is rejected", {
  toy <- make_screening_data()
  dir <- withr::local_tempdir()

  expect_error(embed_corpus(toy, "tfidf", dir = dir, title_col = "missing"), "must contain columns")
  expect_error(embed_corpus(toy, c("a", "b"), dir = dir), "single character string")
  expect_error(embed_corpus(toy, "tfidf", dir = dir, tfidf_max_terms = "many"), "numeric value")
  expect_error(embed_corpus(toy, "tfidf", dir = dir, batch_size = 0), "Batch size")
  expect_error(embed_corpus(toy[1:10, ], "tfidf", dir = dir), "plain variable name")

  duplicated_ids <- toy
  duplicated_ids$eppi_id[2] <- duplicated_ids$eppi_id[1]
  expect_error(embed_corpus(duplicated_ids, "tfidf", dir = dir), "anyDuplicated")

  missing_ids <- toy
  missing_ids$eppi_id[1] <- NA
  expect_error(embed_corpus(missing_ids, "tfidf", dir = dir), "anyNA")
})

test_that("each column argument must be a single name", {
  toy <- make_screening_data()
  dir <- withr::local_tempdir()

  expect_error(embed_corpus(toy, "tfidf", dir = dir, id_col = c("a", "b")), "single column name")
  expect_error(embed_corpus(toy, "tfidf", dir = dir, title_col = c("title", "abstract")), "single column name")
  expect_error(embed_corpus(toy, "tfidf", dir = dir, abstract_col = NULL), "single column name")
  expect_error(embed_corpus(toy, "tfidf", dir = dir, id_col = 1), "single column name")
})

# The sentence-transformers branch, with Python replaced by a fake
test_that("sentence-transformers embeddings get numbered columns and a safe file name", {
  toy <- make_screening_data()
  dir <- withr::local_tempdir()
  fake_model <- list(encode = function(text, batch_size) matrix(1, nrow = length(text), ncol = 3))
  local_mocked_bindings(
    use_python = function(...) NULL,
    import = function(...) list(SentenceTransformer = function(...) fake_model),
    .package = "reticulate"
  )

  suppressMessages(
    path <- embed_corpus(toy, model = "org/model", dir = dir, python_dir = "python")
  )

  expect_equal(basename(path), "toy_org--model.rds")
  emb <- readRDS(path)
  expect_equal(colnames(emb), c("V1", "V2", "V3"))
  expect_equal(rownames(emb), as.character(toy$eppi_id))
})

test_that("a failing Python setup gives a clear error", {
  toy <- make_screening_data()
  dir <- withr::local_tempdir()
  local_mocked_bindings(
    use_python = function(...) stop("no such python"),
    .package = "reticulate"
  )

  suppressMessages(
    expect_error(
      embed_corpus(toy, model = "some-model", dir = dir, python_dir = "python"),
      "Could not set up Python"
    )
  )
})
