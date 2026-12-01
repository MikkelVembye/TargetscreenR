#' @title Simulate target-based priority screening for one design and keep the best runs
#'
#' @description
#' `targetscreen` runs the priority-screening workflow `iterations` times for ONE design (one set
#' of `alpha`, `R_c`, `c_target` and so on). Only the random seed changes between iterations. It
#' returns a performance summary over all iterations, and the prioritized data of the best runs.
#'
#' Saving the prioritized data of every iteration would be heavy. Instead, each iteration only
#' stores its seed and a few numbers. The best runs are found from these numbers, and then run
#' again with their seeds to get their prioritized data. This works because the same seed always
#' gives the same prioritized data.
#'
#' Iteration `i` uses the seed `seed + i`. Raising `iterations` adds new runs and leaves the
#' existing ones unchanged.
#'
#' @details
#' ```text
#' AI-assisted target-based priority screening workflow
#' Full algorithmic version and short table version
#' ALGORITHM 1    AI-assisted target-based priority screening
#' Input: N candidate records: P= {P_1,...,P_N}; seed records S; AI screening model A; machine-learning classifier M; target recall c; desired reliability R_c.
#' Output: A set of records identified as potentially eligible by human reviewers.
#' 1:	Deduplicate all candidate records in P.
#' 2:	Remove records without abstracts for manual human screening.
#' 3:	Construct a test set V consisting of all seed records S and 200 randomly sampled records from P.
#' 4:	Develop and validate the AI screening model A on V  until all seed records are identified with satisfactory specificity.
#' 5:	Apply A to all remaining records in P defined as P_s.
#' 6:	Let A^+ denote records classified as potentially eligible by A in P_s, and let A^- denote records not classified as potentially eligible by A in P_s.
#' 7a:	Human reviewers independently double-screen all A^+, including AI-included non-seed records from V. Define AH^+ as all non-seed records included both by A and humans up to this point.
#' Or
#' 7b:         Human reviewers do not screen  A^+ and AH^+ is then defined as all non-seed records included by A only up to this point.
#' 8:	Calculate the required number of target records:
#' k_min= ⌈ln^((1-R_c))/(ln^c )⌉
#' 9:	Start with an empty target set T=∅.
#' 10:	while |T| < k_min and 〖AH〗^+≠ ∅ do
#' 11:	    Randomly pick a record, denoted P_i, from 〖AH〗^+.
#' 	    Then
#' 12:	        T ← T ∪ {P_i}.
#' 13:	    Place P_i back into 〖AH〗^+, thereby allowing it to be selected again in future rounds.
#' 14:	Define the included training set as:
#' I = S∪(〖AH〗^+\ T)
#' 15:	Randomly sample an irrelevant training set E such that:
#' |E| = |I|
#' 16:	Train M using the included training set I and the irrelevant training set E.
#' 17:	Define the priority-screening set as:
#' P^*  = A^-∪ T
#' 18:	Use M to rank all records in P^*.
#' 19:	while all records in T have not been identified do
#' 20:	    Two human reviewers screen the next record proposed by M.
#' 21:             Stop if all target records and held-out seed records have been identified, or if the 39% screening cap is reached.
#' 22:	return all records identified as potentially eligible by the human reviewer.
#' 
#' 
#' Short table version
#' Step	Procedure
#' Input	Candidate records P = {P_1  ,...,P_N}, seed records S, AI model A, machine-learning classifier M, target recall c, and desired reliability R_c.
#' 1	Deduplicate P. Records without abstracts will be removed from the AI/ML workflow and screened manually.
#' 2	Construct a test set V from all seed records plus 200 randomly sampled records. Develop and validate A until all seed records are identified with satisfactory specificity.
#' 3	Apply A to the remaining records. Let A^+ denote AI-included records and A^- denote AI-excluded records.
#' 4a	Human reviewers independently double-screen all A^+plus AI-included records from V. Define AH^+ as all non-seed records included both by A and humans up to this point.
#' 4b	Human reviewers do not screen  A^+ and AH^+ is then defined as all non-seed records included by A only up to this point.
#' 5	Calculate the required number of target records: k_min= ⌈ln^((1-R_c))/(ln^c )⌉
#' 6	Draw records from 〖AH〗^+ using random sampling with replacement until the target set T contains k_min relevant records.
#' 7	Define the included training set as I = S∪(〖AH〗^+\ T). Randomly sample the same number of irrelevant records, E, so that |E|=|I|.
#' 8	Train M using the included training records I and the sampled irrelevant records E.
#' 9	Define the priority-screening set as P^*  = A^-∪ T.
#' 10	Use M to rank P^*. Two human reviewers screen records in priority order until all records in T are identified, or until the 39% screening cap is reached.
#' Output	All records identified as potentially eligible by human reviewers.
#' ```
#'
#' **What is a best run?** The runs with the highest `workload_saved` are the best. `keep_pct` sets
#' how many are kept: `0.05` keeps the best 5 percent.
#'
#' Remember that the best runs are the luckiest target draws: the target records happened to be
#' ones the ranking puts early. Use them to show what is possible, not to report how well the
#' method performs. Use the averages in `summary` for that. A run is picked on workload only, so
#' check its `recall` and `n_missed` in `iterations`.
#'
#' **Recall.** Only reported when `data` has finally included studies (`included_final == 1`).
#' `recall` is the share of them you end up with when screening stops at the last target, and
#' `n_missed` is the number not found. Seed studies and records included by the AI count as found.
#' Studies the AI missed are never seeds, so they only count as found if screening reaches them.
#'
#' **Workload.** Every screened record counts two human decisions. With
#' `included_var = "decision_binary"` (fully automated) the humans do not screen the AI-included
#' records first; they only screen the test set and the ranked list.
#'
#' **Check.** After the rerun, `workload_saved` is compared with the number stored in the first
#' pass. If they differ, there is a warning. It would mean that something other than the seed
#' (for example different data or embeddings) changed the result.
#'
#' @param data Data frame with one row per record. It must contain the record id column (`id_col`,
#'   `eppi_id` by default, unique), `included_final` (1 = finally included, 0 = not),
#'   `decision_binary` (AI screening decision, 1 = include) and the column named in `included_var`.
#'   `included_final`, `decision_binary` and `human_code` (if present) must be 1 or 0, not `NA`,
#'   except in training records (see `training_var`).
#'   The column `human_code` (human screening decision, 1 = include) is optional. Without it,
#'   `included_var` cannot be `"human_and_ai_in"` unless that column already exists.
#'
#'   Pass the data frame by its plain variable name, and use the same name as in [embed_corpus()]
#'   (e.g. `combined_data` in both). The name is used to find the saved embeddings.
#' @param model Character string with the embedding model that was used in [embed_corpus()], e.g.
#'   `"all-MiniLM-L6-v2"` or `"tfidf"`.
#' @param n_irrelevant_test_records Integer. Number of records that both the AI and the humans
#'   excluded, to be drawn as the irrelevant test set used for training. Default is 200.
#' @param included_var Character string naming the column that marks records included by both the
#'   AI and the human reviewers (AH+). Default is `"human_and_ai_in"`. The target set is sampled
#'   from the records where this column is 1.
#' @param c_target Numeric in (0, 1). The recall you want to reach, i.e. the share of all relevant
#'   records you want to find. `c_target = 0.95` means "find at least 95 out of every 100 relevant
#'   records". Default is 0.95. This is the goal for one screening project.
#' @param R_c Numeric in (0, 1). The reliability you want, i.e. how sure you want to be that
#'   `c_target` is really reached. Default is 0.95. The target set is drawn at random, so with bad
#'   luck a screening project can end below the goal. `R_c` is the chance that this does not happen.
#'   `R_c = 0.95` means a 95 percent chance of finding at least `c_target` of the relevant records,
#'   and a 5 percent (1 in 20) risk of finding fewer.
#'
#'   The chance of reaching `c_target` is at least `1 - c_target^k`. Since `k` is rounded up, this is
#'   usually a little higher than `R_c`.
#'
#'   The guarantee holds for relevant records like those the target set is drawn from (AH+). It
#'   covers records the AI missed only if the classifier ranks them like the target records. Use
#'   `ai_miss_pct` to test this.
#' @param alpha Numeric. Chooses the classifier. `0` is Ridge logistic regression (default), `1` is
#'   LASSO, a value between 0 and 1 is Elastic Net, and `2` uses a random forest instead.
#' @param ai_miss_pct Numeric between 0 and 1. Share of the finally included studies to flip to
#'   AI-missed, to simulate an AI screener that misses relevant records. Default is 0 (no flipping),
#'   and 1 means the AI missed all of them.
#' @param seed_pct Numeric between 0 and 1. Share of the AI-caught finally included studies used as
#'   seed studies. Default is 1 (all of them). Use a lower value if you have few good seed studies,
#'   and 0 for no seed studies at all (then only the records the AI and the humans agree on, minus
#'   the target, are used to train the classifier). The studies that are not used as seeds go back
#'   into the candidate pool as ordinary records.
#' @param seed_train_pct Numeric between 0 and 1. Share of the seed studies used for training the
#'   classifier. The rest are held out and are added to the ranked set as extra validation records.
#'   Default is 1 (all seed studies are used for training, none are held out). Lower it, for example
#'   to 0.5, to keep some seed studies out of the training as a test.
#' @param embed_dir Character string with the folder where the embeddings are saved and read.
#'   Default is the current working directory. If no embeddings exist yet for this data frame and
#'   model, they are created with [embed_corpus()] before the first iteration (`data` then needs the
#'   title and abstract columns). This can take a while.
#' @param iterations Integer. Number of times to run the design. Default is 1000.
#' @param seed Integer. Start value for the seeds. Iteration `i` uses `seed + i`. The seeds are
#'   what lets the best runs be recreated. If no `seed` is given, `123` is used and there is a
#'   warning.
#' @param keep_pct Numeric in (0, 1]. Share of the runs to keep, counted from the best.
#'   `0.01` keeps the best 1 percent and `0.05` the best 5 percent. At least one run is always
#'   kept. Default is 0.05.
#' @param python_dir Character string with the path to the Python executable, or NULL. Only used
#'   if the embeddings do not exist yet and `model` is a sentence-transformers model. If NULL, an
#'   installed Python with sentence-transformers is looked for, see [embed_corpus()].
#' @param id_col Character string with the name of the unique record id column. Default is
#'   "eppi_id".
#' @param title_col Character string with the name of the title column. Default is "title".
#' @param abstract_col Character string with the name of the abstract column. Default is
#'   "abstract".
#' @param training_var Character string with the name of a column that marks training records.
#'   Default is "training". Records with `training == 1` have already been screened and excluded
#'   (for example edge cases). They are always used as negative training examples, and are not
#'   candidates for screening and do not count in the workload. If `data` has no such column,
#'   nothing changes.
#'
#' @return A list with:
#'   \item{summary}{A one-row data frame with the design, the number of iterations
#'     (`n_sim`), the mean workload saved (`wl_mean`, `wl_se`), the mean share of records needed
#'     to find the target (`need_see_mean`, `need_see_se`) and the number of kept runs (`n_kept`).
#'     With finally included studies there are also the mean recall (`recall_mean`) and the share
#'     of iterations with a recall of at least `c_target` (`reliability`).}
#'   \item{iterations}{A data frame with one row per iteration, sorted by `workload_saved` from
#'     highest to lowest (`iteration` gives the original order). `workload_saved`,
#'     `pct_needed_to_find_target` and `recall` are rounded to 3 decimals. The columns are
#'     `iteration`, `seed`, `workload_saved`, `pct_needed_to_find_target` and `kept`, plus
#'     `n_missed` and `recall` when there are finally included studies.}
#'   \item{best_seeds}{The seeds of the kept runs, best first.}
#'   \item{best}{A named list with the prioritized data of the kept runs (named by seed), best
#'     first.}
#'
#' @examples
#' \dontrun{
#' embed_corpus(combined_data, model = "tfidf", dir = "embeddings")
#'
#' res <- targetscreen(
#'   data = combined_data,
#'   model = "tfidf",
#'   c_target = 0.90,
#'   R_c = 0.95,
#'   alpha = 0,
#'   embed_dir = "embeddings",
#'   iterations = 500,
#'   seed = 123,
#'   keep_pct = 0.05
#' )
#'
#' res$summary      # performance over all iterations
#' res$best_seeds   # seeds of the best 5 percent
#' res$best[[1]]    # prioritized data of the very best run
#' }
#' @export
targetscreen <-
  function(
    data,
    model = "all-MiniLM-L6-v2",
    n_irrelevant_test_records = 200,
    included_var = "human_and_ai_in",
    c_target = 0.95,
    R_c = 0.95,
    alpha = 0,
    ai_miss_pct = 0,
    seed_pct = 1,
    seed_train_pct = 1,
    embed_dir = NULL,
    iterations = 1000,
    seed,
    keep_pct = 0.05,
    python_dir = NULL,
    id_col = "eppi_id",
    title_col = "title",
    abstract_col = "abstract",
    training_var = "training"
  ) {

  # The embedding file is found through the name of the data frame, so pass it on by name
  data_name <- paste(deparse(substitute(data)), collapse = "")

  ######################################################
  # Initial checks
  ######################################################
  if (missing(seed)) {
    warning("No `seed` was given. Using 123 as the default seed.")
    seed <- 123
  }

  if (!is.numeric(seed) || length(seed) != 1) {
    stop("`seed` must be a single numeric value. The seeds are needed to recreate the best runs.")
  }

  if (!is.numeric(iterations) || length(iterations) != 1 || iterations < 1) {
    stop("`iterations` must be a positive number.")
  }

  if (!is.numeric(keep_pct) || length(keep_pct) != 1 || keep_pct <= 0 || keep_pct > 1) {
    stop("`keep_pct` must be a numeric value in (0, 1].")
  }

  # Everything that is the same in every iteration. Only the seed changes. Therefore, seed is not included here.
  design <- list(
    data = data, 
    data_name = data_name, 
    model = model,
    n_irrelevant_test_records = n_irrelevant_test_records,
    included_var = included_var, 
    c_target = c_target, 
    R_c = R_c, 
    alpha = alpha,
    ai_miss_pct = ai_miss_pct,
    seed_pct = seed_pct,
    seed_train_pct = seed_train_pct,
    embed_dir = embed_dir,
    id_col = id_col,
    title_col = title_col,
    abstract_col = abstract_col,
    training_var = training_var
  )

  # Embed the corpus once, before the iterations. If the embeddings already exist this is skipped.
  # It is done here, not inside the iterations, as their messages are muted and it can take a while.
  embed_corpus(data, model = model, python_dir = python_dir, dir = embed_dir, id_col = id_col,
               title_col = title_col, abstract_col = abstract_col, data_name = data_name)

  ######################################################
  # Pass 1: run every iteration, keep only the seed and the numbers
  ######################################################
  # Iteration j always gets seed + j, so raising `iterations` adds replicates without changing
  # the existing ones
  iteration_seeds <- seed + seq_len(iterations)

  iteration_results <- lapply(seq_len(iterations), function(i) {
    s <- .summarise_run(.run_iteration(iteration_seeds[[i]], design)) # Get the metrics for this iteration to compare with other iterations
    # n_missed and recall are only there when there are finally included studies
    tibble::as_tibble(c(list(iteration = i, seed = iteration_seeds[[i]]), s))
  })
  results <- do.call(rbind, iteration_results)

  ######################################################
  # Pick the best runs: the highest workload saved
  ######################################################
  candidate_idx <- which(!is.na(results$workload_saved))
  n_keep <- if (length(candidate_idx) == 0L) 0L else max(1L, ceiling(keep_pct * length(candidate_idx)))

  # Highest workload_saved first; ties keep the order of the iterations
  best_idx <- candidate_idx[order(-results$workload_saved[candidate_idx])][seq_len(n_keep)]
  results$kept <- seq_len(nrow(results)) %in% best_idx

  if (n_keep == 0L) {
    warning("No iteration gave a workload saved, so no best runs were kept.", call. = FALSE)
  }

  ######################################################
  # Pass 2: run the best seeds again to get the prioritized data
  ######################################################
  best_seeds <- results$seed[best_idx]

  best <- lapply(best_seeds, .run_iteration, design = design)
  names(best) <- best_seeds

  # Same seed should give the same result as in pass 1
  for (k in seq_along(best_idx)) {
    stored <- results$workload_saved[best_idx[[k]]]
    rerun <- attr(best[[k]], "screen_decisions_info")$workload_saved
    if (!isTRUE(all.equal(stored, rerun))) {
      warning("Seed ", best_seeds[[k]], " gave workload_saved ", rerun, " on the rerun but ", stored,
              " in the first pass. Something other than the seed changed the result.", call. = FALSE)
    }
  }

  ######################################################
  # Summary over all iterations
  ######################################################
  summary <- tibble::tibble(
    data_name = data_name, model = model, included_var = included_var,
    c_target = c_target, R_c = R_c, alpha = alpha,
    ai_miss_pct = ai_miss_pct, seed_pct = seed_pct, seed_train_pct = seed_train_pct,
    n_sim = iterations,
    wl_mean = mean(results$workload_saved, na.rm = TRUE),
    wl_se = .se(results$workload_saved, iterations),
    need_see_mean = mean(results$pct_needed_to_find_target, na.rm = TRUE),
    need_see_se = .se(results$pct_needed_to_find_target, iterations),
    # A NULL column is left out: no recall without finally included studies
    recall_mean = if ("recall" %in% names(results)) mean(results$recall),
    reliability = if ("recall" %in% names(results)) mean(results$recall >= c_target),
    keep_pct = keep_pct,
    n_kept = n_keep
  )

  # Best workload first. The `iteration` column keeps the original order of the runs.
  # The numbers are rounded last, so everything above used the exact values.
  results <- results[order(-results$workload_saved), ]
  round_cols <- intersect(c("workload_saved", "pct_needed_to_find_target", "recall"), names(results))
  results[round_cols] <- lapply(results[round_cols], round, digits = 3)

  list(summary = summary, iterations = results, best_seeds = best_seeds, best = best)
}

