# Small made-up screening data, so the tests need no real data, Python or internet.
#
#   ids   1- 20: finally included studies (AI and humans included them)
#   ids  21- 60: included by AI and humans, but not finally included
#   ids  61- 80: included by the AI only
#   ids  81-200: excluded by both
make_screening_data <- function() {
  withr::local_seed(1)

  group <- rep(c("final", "both", "ai_only", "neither"), times = c(20, 40, 20, 120))

  relevant_words <- c("anxiety", "children", "programme", "prevention", "school",
                      "therapy", "intervention", "adolescents")
  other_words <- c("engine", "market", "soil", "protein", "galaxy", "policy",
                   "network", "climate")

  make_text <- function(relevant) {
    words <- if (relevant) relevant_words else other_words
    paste(sample(words, 12, replace = TRUE), collapse = " ")
  }

  relevant <- group %in% c("final", "both")

  data.frame(
    eppi_id         = seq_along(group),
    title           = vapply(relevant, make_text, character(1)),
    abstract        = vapply(relevant, make_text, character(1)),
    included_final  = as.integer(group == "final"),
    decision_binary = as.integer(group != "neither"),
    human_code      = as.integer(relevant)
  )
}

# .load_embeddings() keeps the last matrix in memory. Clear it so tests do not affect each other.
clear_embedding_cache <- function() {
  cache <- environment(TargetscreenR:::.load_embeddings)$cache
  rm(list = ls(cache), envir = cache)
}

# A temporary folder holding TF-IDF embeddings of `data`, saved under `data_name`
local_embeddings <- function(data, data_name, env = parent.frame()) {
  dir <- withr::local_tempdir(.local_envir = env)
  clear_embedding_cache()
  withr::defer(clear_embedding_cache(), envir = env)
  utils::capture.output(
    TargetscreenR::embed_corpus(data, model = "tfidf", dir = dir, data_name = data_name)
  )
  dir
}
