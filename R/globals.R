# Column names used inside dplyr calls. Declared so R CMD check does not report them as
# undefined variables.
utils::globalVariables(c(
  ".data", "after_ai_decisions", "among_target_decisions", "included_final",
  "test_decisions", "total_decisions", "train_model"
))
