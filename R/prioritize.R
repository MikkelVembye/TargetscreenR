# Run one iteration of the target-based priority screening workflow (Hou & Tipton, 2024): draw the
# target set, train the classifier and rank the records that still need to be screened. Returns the
# ranked data with the workload saved as an attribute. Internal: used by targetscreen().
.generate_prioritized_data <-
    function(
      data,
      model = "all-MiniLM-L6-v2",
      n_irrelevant_test_records = 200,
      included_var = "human_and_ai_in",
      c_target      = 0.95, 
      R_c           = 0.95,
      alpha         = 0, 
      ai_miss_pct   = 0,
      seed_pct      = 1,
      seed_train_pct = 1,
      embed_dir     = NULL,
      seed          = NULL,
      id_col        = "eppi_id",
      title_col     = "title",
      abstract_col  = "abstract",
      training_var  = "training",
      data_name     = NULL
  ) {


  # The embedding file is found through the name of the data frame.
  if (is.null(data_name)) data_name <- paste(deparse(substitute(data)), collapse = "")

  ######################################################
  # Initial checks
  ######################################################
  if (!is.data.frame(data)) {
    stop("`data` must be a data frame.")
  }

  if (!is.character(id_col) || length(id_col) != 1) {
    stop("`id_col` must be a single column name.")
  }

  required_cols <- c(id_col, "included_final", "decision_binary")
  if (!all(required_cols %in% colnames(data))) {
    stop("`data` must contain columns: ", paste(required_cols, collapse = ", "))
  }

  # human_code is optional. Without it, "excluded by the humans" is taken from included_final == 0.
  has_human_code <- "human_code" %in% colnames(data)

  if (included_var == "human_and_ai_in" && !included_var %in% colnames(data) && has_human_code) {
    data[[included_var]] <- as.integer(data[["human_code"]] == 1 & data[["decision_binary"]] == 1)
  }

  if (!is.character(included_var) || length(included_var) != 1 || !included_var %in% colnames(data)) {
    stop("`included_var` must be the name of a column in `data`.",
         if (!has_human_code) " Without a `human_code` column, `human_and_ai_in` cannot be made, so use e.g. included_var = \"decision_binary\"." else "",
         call. = FALSE)
  }

  # The name becomes part of the file name, so it must be a plain variable name
  if (grepl("[^A-Za-z0-9._-]", data_name)) {
    stop("Pass the data frame by its plain variable name (e.g. `combined_data`), not as an expression like `",
         data_name, "`. The name is used to find the saved embeddings.", call. = FALSE)
  }

  if (!is.character(model) || length(model) != 1) {
    stop("`model` must be a single character string.")
  }

  if (!is.numeric(n_irrelevant_test_records) || length(n_irrelevant_test_records) != 1 || n_irrelevant_test_records < 1) {
    stop("`n_irrelevant_test_records` must be a positive number.")
  }

  if (!is.numeric(c_target) || c_target <= 0 || c_target >= 1) {
    stop("`c_target` must be a numeric value in (0, 1).")
  }

  if (!is.numeric(R_c) || R_c <= 0 || R_c >= 1) {
    stop("`R_c` must be a numeric value in (0, 1).")
  }

    # Ensure that alpha is either btween 0 and 1, or 2 for the classifier choice
  if (!is.numeric(alpha) || !(alpha >= 0 && alpha <= 1 || alpha == 2)) {
    stop("`alpha` must be a numeric value in [0, 1] or equal to 2.")
  }

  if (!is.numeric(ai_miss_pct) || ai_miss_pct < 0 || ai_miss_pct > 1) {
    stop("`ai_miss_pct` must be a numeric value in [0, 1].")
  }

  if (!is.numeric(seed_pct) || seed_pct < 0 || seed_pct > 1) {
    stop("`seed_pct` must be a numeric value in [0, 1].")
  }

  if (!is.numeric(seed_train_pct) || seed_train_pct < 0 || seed_train_pct > 1) {
    stop("`seed_train_pct` must be a numeric value in [0, 1].")
  }

  if (is.null(embed_dir)) {
    embed_dir <- getwd() # look in the current working directory if no directory is given
  } else if (!is.character(embed_dir)) {
    stop("`embed_dir` must be a character string.")
  }

  if (!is.null(seed) && (!is.numeric(seed) || length(seed) != 1)) {
    stop("`seed` must be a single numeric value.")
  }

  # Create the embeddings if they do not exist yet
  model_file <- gsub("/", "--", model, fixed = TRUE)
  if (!file.exists(file.path(embed_dir, paste0(data_name, "_", model_file, ".rds")))) {
    message("No embeddings found for '", data_name, "' with model '", model, "'. Creating them now. This can take a while.")
    embed_corpus(data, model = model, dir = embed_dir, id_col = id_col, title_col = title_col,
                 abstract_col = abstract_col, data_name = data_name)
  }

  # Embeddings are a deterministic function of (data, model) so they
  # are looked up here
  embeddings <- .load_embeddings(data_name, model, dir = embed_dir)

  # Every record must have an embedding, otherwise the file is out of date or belongs to other data
  missing_ids <- setdiff(as.character(data[[id_col]]), rownames(embeddings))
  if (length(missing_ids) > 0) {
    stop(length(missing_ids), " of the ", nrow(data), " records have no embedding (e.g. ", id_col, " ",
         paste(utils::head(missing_ids, 3), collapse = ", "), ").\n",
         "The saved embeddings in '", embed_dir, "' for '", data_name, "' and model '", model,
         "' do not match `data`. Delete that .rds file and run again to create new embeddings.",
         call. = FALSE)
  }

  # Training records: already screened excluded records (for example edge cases) that were added to
  # `data` and marked with training_var == 1. They are always used as negative training examples.
  # They are taken out of the candidate pool and do not count in the workload, as they were
  # screened before. Their embeddings are in the same file as the rest of the data.
  training_data <- data[FALSE, , drop = FALSE]
  if (!is.null(training_var) && training_var %in% colnames(data)) {
    is_training <- data[[training_var]] %in% 1
    training_data <- data[is_training, , drop = FALSE]
    data <- data[!is_training, , drop = FALSE]

    if (any(training_data[["included_final"]] %in% 1)) {
      stop("Some records with ", training_var, " == 1 have included_final == 1. Training records are ",
           "used as negative examples, so they must not be relevant.", call. = FALSE)
    }
  }

  # The decision columns must be 1 or 0. Other values would silently leave records out of the
  # ranking or the target set, while they still count in the workload. Training records are taken
  # out above, as they do not need decisions. human_code is only checked if the column exists.
  for (col in intersect(c("included_final", "decision_binary", "human_code"), colnames(data))) {
    values <- data[[col]]

    n_missing <- sum(is.na(values))
    if (n_missing > 0) {
      stop(n_missing, " records have a missing value (NA) in `", col, "`. Every record that is ",
           "not a training record needs 1 or 0.", call. = FALSE)
    }

    other <- !values %in% c(0, 1)
    if (any(other)) {
      stop(sum(other), " records have a value other than 1 or 0 in `", col, "` (e.g. ",
           paste(utils::head(unique(values[other]), 3), collapse = ", "), ").", call. = FALSE)
    }
  }

  total_records <- nrow(data)

  ## For workload saving computation ##
  total_screen_decisions <- total_records * 2

  run_start_time <- Sys.time()

  # One seed governs every random draw below; nothing downstream re-seeds
  if (!is.null(seed)) set.seed(seed)

  # Split off the finally included studies (included_final == 1) from the rest of the candidate pool
  final_inc_studies <- data |> dplyr::filter(included_final == 1)
  data              <- data |> dplyr::filter(included_final == 0)

  # Ground truth
  total_true_relevant <- nrow(final_inc_studies)

  # Draw the irrelevant test set only from records both AI and human excluded. At this point `data`
  # holds only records with included_final == 0, so without human_code the AI decision is enough.
  if (has_human_code) {
    irrelevant_pool_idx <- which(data[["human_code"]] == 0 & data[["decision_binary"]] == 0)
  } else {
    irrelevant_pool_idx <- which(data[["decision_binary"]] == 0)
  }
  if (length(irrelevant_pool_idx) < n_irrelevant_test_records) {
    stop("Only ", length(irrelevant_pool_idx), " records were excluded by both the AI and the humans, ",
         "but n_irrelevant_test_records is ", n_irrelevant_test_records, ". Lower n_irrelevant_test_records.",
         call. = FALSE)
  }
  irrelevant_test_study_idx <- sample(irrelevant_pool_idx, size = n_irrelevant_test_records)
  irrelevant_test_study <- data[irrelevant_test_study_idx, , drop = FALSE]

  ## Number of screener decisions needed to be made to create this data ##
  n_screen_decisons_test <- nrow(irrelevant_test_study) * 2    
      
  data <- data[-irrelevant_test_study_idx, , drop = FALSE]
      
  # Artificially flip decision_binary to 0 for a share of ALL the finally included studies
  n_flip <- round(ai_miss_pct * nrow(final_inc_studies))

  if (n_flip > 0L) {
    flip_idx <- sample.int(nrow(final_inc_studies), size = n_flip)
    final_inc_studies[["decision_binary"]][flip_idx] <- 0L
  }

  # The AI-missed studies (missed for real or flipped above) can not be seeds. They are ranked
  # with the other AI-excluded records, so screening has to find them.
  is_caught <- final_inc_studies[["decision_binary"]] %in% 1
  caught_final_inc <- final_inc_studies[is_caught, , drop = FALSE]
  ai_missed <- final_inc_studies[!is_caught, , drop = FALSE]

  # Extract seed studies as a percentage of the finally included studies the AI caught.
  # There can be few seed studies, or none: with seed_pct = 0 (or when the share rounds to 0)
  # the classifier is trained without seed studies.
  n_seed <- as.integer(round(seed_pct * nrow(caught_final_inc)))

  if (n_seed == 0L) {
    known_seed_studies <- caught_final_inc[FALSE, , drop = FALSE]
    non_seed_final_inc <- caught_final_inc
  } else {
    # The training part of the seeds needs at least 1 study. If some seeds are held out
    # (seed_train_pct < 1), the held-out part needs at least 1 study too.
    n_seed_train <- round(seed_train_pct * n_seed)
    if (n_seed_train < 1 || (seed_train_pct < 1 && n_seed_train > n_seed - 1)) {
      stop("With ", n_seed, " seed studies and seed_train_pct = ", seed_train_pct, ", ", n_seed_train,
           " would be used for training and ", n_seed - n_seed_train, " held out. ",
           "Training needs at least 1, and if some are held out, so does the held-out part. ",
           "Change seed_pct or seed_train_pct (1 uses all seeds for training).", call. = FALSE)
    }

    seed_idx <- sample.int(nrow(caught_final_inc), size = n_seed)
    known_seed_studies <- caught_final_inc[seed_idx, , drop = FALSE]
    non_seed_final_inc <- caught_final_inc[-seed_idx, , drop = FALSE]
  }

  # Candidate pool P = data, with the non-seed finally included studies folded back in as ordinary records
  data <- 
    data |> 
    dplyr::bind_rows(non_seed_final_inc) 

  # Step 6: Let 𝐀+ denote records classified as potentially eligible by 𝒜, and let 𝐀− denote records not classified as potentially eligible by 𝒜.
  a_minus <- dplyr::bind_rows(data |> dplyr::filter(.data[["decision_binary"]] == 0), ai_missed)

  # Step 7: Define 𝐀𝐇+ as all non-seed records with included_var == 1 up to this point.
  ah_plus <- data |> dplyr::filter(.data[[included_var]] == 1)
  if (nrow(ah_plus) == 0) {
    stop("No records have ", included_var, " == 1 outside the seed studies, so no target set can be drawn.",
         call. = FALSE)
  }

  # Number of human screening decisions needed to be made. Golden route: humans double-screen all
  # of A+. Silver route (included_var = "decision_binary"): A+ is not screened by humans first.
  fully_automated <- included_var == "decision_binary"
  included_ai_dat <- data |> dplyr::filter(.data[["decision_binary"]] == 1)
  n_screen_decision_after_ai_screen <- if (fully_automated) 0 else nrow(included_ai_dat) * 2

  # Steps 8-14: target set T, sampled with replacement from AH+ until k_min relevant records are
  # found (Hou & Tipton)
  target <- sample_target(
    data = data,
    relevant_col = included_var,
    c_target = c_target,
    R_c = R_c,
    id_col = id_col,
    seed = NULL # Set seed to null to allow for variance across simulations
  ) |>
    suppressWarnings()

  target_ids <- target$target_ids

  # Step 15: Randomly split the correctly-caught seed studies into a training set 𝐒t and a
  # held-out validation set 𝐒v.
  St_idx <- sample.int(nrow(known_seed_studies), size = round(seed_train_pct * nrow(known_seed_studies)))
  St <- known_seed_studies[St_idx, ]
  Sv <- known_seed_studies[-St_idx, ]

  # Step 16: Define the included training set as: 𝐈 = 𝐒t%∪(𝐀𝐇+\ 𝐓)
  I_set <- dplyr::bind_rows(St, ah_plus |> dplyr::filter(!.data[[id_col]] %in% target_ids))

  # Of the truly relevant studies, how many are already known via the training set I_set
  known_relevant_n <- sum(I_set[["included_final"]] == 1, na.rm = TRUE)

  # Step 17: Randomly sample an irrelevant training set 𝐄. The training records (if any) are always
  # in E, and E is filled up with random records to the size of I.
  E_set <-
    irrelevant_test_study |>
    dplyr::slice_sample(
      n = max(0L, nrow(I_set) - nrow(training_data)),
      replace = FALSE
    ) |>
    dplyr::bind_rows(training_data)

  # Embeddings are precomputed over the whole corpus, so every record an iteration can draw is
  # already present; rows are pulled by record id. Duplicated ids (E_set is sampled with
  # replacement) resolve to the same row, as before.
  emb_rows <- function(ids) {
    idx <- match(as.character(ids), rownames(embeddings))
    embeddings[idx, , drop = FALSE]
  }

  # Step 18: Train ℳ using the included training set 𝐈 and the irrelevant training set 𝐄.
  train_ids <- c(I_set[[id_col]], E_set[[id_col]])
  x_train   <- emb_rows(train_ids)
  y_train   <- c(rep(1L, nrow(I_set)), rep(0L, nrow(E_set)))

  if (alpha == 2) {
    fit <- ranger::ranger(x = x_train, y = factor(y_train, levels = c(0, 1)), probability = TRUE)
  } else {
    fit <- glmnet::cv.glmnet(x = x_train, y = y_train, family = "binomial", alpha = alpha)
  }

  # Step 19: Define the priority-screening set as: 𝐏∗ = 𝐀−∪ 𝐓 ∪ 𝐒v%
  ## We need to remove the E studies from a_minus here.    
      
  #a_minus <- a_minus |> dplyr::filter(!.data[["eppi_id"]] %in% E_set[["eppi_id"]])
      
  P_star <- dplyr::bind_rows(a_minus, target$target_set, Sv) |>
    dplyr::distinct(.data[[id_col]], .keep_all = TRUE)

  # Step 20: Use ℳ to rank all records in 𝐏∗.
  x_pstar <- emb_rows(P_star[[id_col]])
  
  if (alpha == 2) {
    P_star$priority_score <- stats::predict(fit, data = x_pstar)$predictions[, "1"]
  } else {
    P_star$priority_score <- as.numeric(stats::predict(fit, newx = x_pstar, s = "lambda.min", type = "response"))
  }
  
  P_star <- P_star[order(-P_star$priority_score), ]   
  P_star$row_number     <- seq_len(nrow(P_star))
        
  #P_star$is_target      <- P_star[["eppi_id"]] %in% target_ids
  #P_star$is_seed <- P_star[["eppi_id"]] %in% Sv[["eppi_id"]]

  # Get the run time in seconds
  run_time_sec <- as.numeric(difftime(Sys.time(), run_start_time, units = "secs"))
       
  attr(P_star, "total_records") <- total_records
  attr(P_star, "total_true_relevant") <- total_true_relevant
  attr(P_star, "known_relevant_n") <- known_relevant_n

  attr(P_star, "info_dat") <- tibble::tibble(
      data_name = data_name,
      model = model, 
      c_target = c_target,
      R_c = R_c,
      alpha = alpha,
      seed_pct = seed_pct,
      seed_train_pct = seed_train_pct,
      included_var = included_var,
      ai_miss_pct = ai_miss_pct,
      n_training_records = nrow(training_data),
      run_time_sec = run_time_sec
  ) |> 
    dplyr::mutate(
      train_model = dplyr::case_when(
        alpha == 2 ~ "Random Forest",
        alpha == 1 ~ "LASSO",
        alpha == 0 ~ "Ridge",
        alpha > 0 & alpha < 1 ~ "Elastic Net",
        .default = "Check model"
      )
    ) |> 
    dplyr::relocate(train_model, .after = model)
  
      
  res <- 
    P_star |> 
    dplyr::mutate(
      is_target = dplyr::if_else(.data[[id_col]] %in% target_ids, 1L, 0L),
      is_seed = dplyr::if_else(.data[[id_col]] %in% Sv[[id_col]], 1L, 0L),
      is_ai_missed = dplyr::if_else(.data[[id_col]] %in% ai_missed[[id_col]], 1L, 0L)
    )
  
  target_rows <- res$row_number[res$is_target == 1L]

  if (length(target_rows) == 0L) {
    stop("No target rows found.", call. = FALSE)
  }

  last_target_row <- max(target_rows, na.rm = TRUE)
  within_target <- seq_len(last_target_row)

  ## Number of human screening decisions to be made in the ranked list: two humans screen every
  ## record down to the last target. In the golden route the targets were already screened as part of A+.
  rows_to_screen <- if (fully_automated) last_target_row else sum(res$is_target[within_target] != 1L)
  n_screen_decisions_in_target_dat <- rows_to_screen * 2

  attr(res, "screen_decisions_info") <- 
    tibble::tibble(
      total_decisions = total_screen_decisions,
      test_decisions = n_screen_decisons_test,
      after_ai_decisions = n_screen_decision_after_ai_screen,
      among_target_decisions = n_screen_decisions_in_target_dat,
      workload_saved = (total_decisions - test_decisions - after_ai_decisions - among_target_decisions)/total_decisions
    )    
      
  res 
      
}