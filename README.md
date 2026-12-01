# TargetscreenR: Target-based screening in R for systematic reviewing

TargetscreenR combines screening by artificial intelligence (AI), machine
learning (ML) and human reviewers to reduce the human workload in title and
abstract screening for systematic reviews, while statistically safeguarding the
screening. The package builds on the target-based method of [Hou &amp; Tipton
(2024)](https://doi.org/10.1002/jrsm.1690). The records are first screened by an
AI model. The records excluded by the AI are then ranked by an ML classifier and
screened by human reviewers in ranked order until a small random set of *target
studies* has been identified. This provides a clear stopping rule.

## Method

The method is based on an algorithm for AI-assisted target-based priority
screening developed by Vembye &amp; Olsen (citeXXXX), which extends the method of Hou and
Tipton (2024). The full algorithm is given in the help page of `targetscreen()`.

All titles and abstracts are screened with AIscreenR. The target studies are then
drawn either from the records included by the AI (fully automated,
`included_var = "decision_binary"`) or from the records included by both the AI
and two human reviewers (default, `included_var = "human_and_ai_in"`).

The target studies are kept out of the training data, and an ML classifier ranks
them together with the excluded records. The ranking is repeated with new
target sets, and the best sets are retained (`keep_pct`). Screening stops once
all target studies have been identified.

The number of target studies is given by

$$
k = \left\lceil \frac{\ln(1 - \text{reliability})}{\ln(\text{target recall})} \right\rceil
$$

A target recall of 90% with a reliability of 95% thus requires 29 target studies.

## Installation

The development version of TargetscreenR can be installed from
[GitHub](https://github.com/):

```r
# Packages used by TargetscreenR
install.packages(c("dplyr", "tibble", "glmnet", "ranger", "text2vec", "stopwords", "reticulate"))

# install.packages("remotes")
remotes::install_github("MikkelVembye/TargetscreenR")

# For the AI screening step
install.packages("AIscreenR")
```

## Data format

The input is a data frame with one row per record.

| Column              | Content                                                                                                 |
| ------------------- | ------------------------------------------------------------------------------------------------------- |
| `eppi_id`         | Unique record id                                                                                        |
| `title`           | Title                                                                                                   |
| `abstract`        | Abstract                                                                                                |
| `decision_binary` | AI decision (1 = include, 0 = exclude)                                                                  |
| `human_code`      | Only for the human approach. 1 = included by the humans. Use 0, not `NA`, for records not screened    |
| `included_final`  | 1 for records known to be relevant (seed studies, or final decisions of a finished review), 0 otherwise |
| `training`        | Optional. 1 = a record already screened and excluded, used only as a negative training example          |

`decision_binary`, `included_final` and `human_code` (if present) must be 1 or 0,
not `NA`, except in training records.

Other names for the id, title and abstract columns can be specified with
`id_col`, `title_col` and `abstract_col`.

## Example: from screening to results

The example follows one data set through the whole workflow. The data are 2,590
records from a search on the FRIENDS preventive programme for reducing anxiety in
children and adolescents, and they are included in AIscreenR. The data set holds
the id, title and abstract of each record together with the human screening
decision (`human_code`).

### Loading the data

The records are loaded into a data frame named `friends_data`. The same data
frame is used in all the following steps.

```r
library(AIscreenR)
library(TargetscreenR)
library(dplyr)

friends_data <- readRDS(system.file("extdata", "friends_dat.rds", package = "AIscreenR"))
```

### Screening with AI

The titles and abstracts are screened with
[AIscreenR](https://github.com/MikkelVembye/AIscreenR) according to a prompt
that describes the inclusion criteria of the review. This step requires an API
key, which can be stored with `set_api_key()`, and it is charged by the API
provider.

```r
prompt <- "We are screening studies for a systematic literature review. The topic of
the systematic review is the effect of the FRIENDS preventive programme on
reducing anxiety symptoms in children and adolescents. The FRIENDS programme is a
10-session manualised cognitive behavioural therapy (CBT) programme which can be
used as both prevention and  treatment of child and youth anxiety.  The study
should focus exclusively on this topic  and we are exclusively searching  for
studies with a treatment and a comparison group.  For each study, I would like
you to assess:  1) Is the study about the FRIENDS preventive programme? 2) Is the
study estimating an effect between a treatment and control/comparison group?"

ai <- tabscreen_gpt(
  data = friends_data,
  prompt = prompt,
  studyid = eppi_id,
  title = title,
  abstract = abstract,
  model = "gpt-6-luna",
  overinclusive = FALSE
)
```

### Preparing the data

The AI decisions are added to the data by record id. Failed requests have no
decision, and can be screened again with `screen_errors()` from AIscreenR before
this step.

The column `included_final` marks the records already known to be relevant. Write
their ids in `seed_ids`, or leave it empty if there are none.

```r
# ai <- screen_errors(ai)   # only if some requests failed

friends_data <- friends_data |>
  left_join(select(ai$answer_data, eppi_id, decision_binary), by = "eppi_id")

seed_ids <- c()   # eppi_id of records you know are relevant
friends_data$included_final <- as.integer(friends_data$eppi_id %in% seed_ids)
```

### Embedding the records

Each title and abstract is converted into numbers that the ML classifier can use.
This only has to be done once. The model `"tfidf"` is used here.

```r
embed_corpus(friends_data, model = "tfidf", dir = "embeddings")
```

The data should be passed by its plain variable name, since the name is used to
locate the saved embeddings.

### Ranking the records

The function `targetscreen()` draws a target set, trains a classifier and ranks
the records. This is repeated a number of times, where only the random seed
changes between the iterations. With a target recall of 90% and a reliability of
95%, each target set is drawn with 29 draws from the records included by both the
AI and the human reviewers, and at least 29 such records are therefore required.
In addition, 200 records excluded by both are set aside and used as irrelevant
training examples.

```r
res <- targetscreen(
  data = friends_data,
  model = "tfidf",
  included_var = "human_and_ai_in",  # "decision_binary" for the fully automated approach
  c_target = 0.90,                   # target recall
  R_c = 0.95,                        # reliability
  alpha = 0,                         # ridge regression
  embed_dir = "embeddings",
  iterations = 100,
  seed = 123,
  keep_pct = 0.05                    # keep the best 5 percent of the iterations
)
```

### Reading the results

The object `res` holds the average performance across all iterations
(`summary`), one row per iteration (`iterations`) and the ranked records of the
best iterations (`best`). In the summary, `wl_mean` is the average share of
screening decisions saved, and `need_see_mean` is the average share of the ranked
list that has to be screened before the last target study is found. The workload
counts two human screeners per record. If the data has finally included studies,
`recall_mean` is the average share of them that is found, and `reliability` is
the share of iterations that reach the target recall. Seed studies and studies
included by the AI count as found. Studies the AI missed are never used as seeds.

```r
res$summary
res$iterations
```

The first element of `res$best` is the ranking with the highest workload saved.
The column `row_number` gives the screening order, and `is_target` marks the
target studies. Screening stops at the last target study, so the records to be
screened are those down to this row.

```r
best <- res$best[[1]]
stop_row <- max(best$row_number[best$is_target == 1])
to_screen <- best[best$row_number <= stop_row, ]
```

## Embedding models and classifiers

| `model`                           | Description                                                      |
| ----------------------------------- | ---------------------------------------------------------------- |
| `"tfidf"`                         | Term frequency-inverse document frequency. No Python needed      |
| `"all-MiniLM-L6-v2"` (default)    | Very light sentence-transformers model. Truncates long abstracts |
| `"BAAI/bge-m3"`                   | Sentence-transformers model                                      |
| `"Alibaba-NLP/gte-base-en-v1.5"`  | Sentence-transformers model                                      |
| `"Alibaba-NLP/gte-large-en-v1.5"` | Sentence-transformers model                                      |

The sentence-transformers models require Python. The package searches for an
installed Python with `sentence-transformers`, and otherwise lets
[reticulate](https://rstudio.github.io/reticulate/) set one up. A path can also
be provided with `python_dir`.

The models in the table are examples. Other embedding models can be used by
giving the model name as it appears on
[Hugging Face](https://huggingface.co/models?library=sentence-transformers),
provided that the model works with `sentence-transformers`. Models that require
additional arguments, such as a task, are not supported. Since a model is allowed
to run its own code when it is loaded (`trust_remote_code`), only models from
trusted sources should be used.

The classifier is chosen with `alpha`, where `0` is ridge regression, `1` is
LASSO, values in between are elastic net, and `2` is a random forest.

## References

Hou, Z., & Tipton, E. (2024). Enhancing recall in automated record screening:
A resampling algorithm. *Research Synthesis Methods*, 15(3), 372-383.
[https://doi.org/10.1002/jrsm.1690](https://doi.org/10.1002/jrsm.1690)

Vembye, M. H., Christensen, J., Mølgaard, A. B., & Schytt, F. L. W. (2025).
Generative pretrained transformer models can function as highly reliable second
screeners of titles and abstracts in systematic reviews: A proof of concept and
common guidelines. *Psychological Methods*. 1-20
[https://doi.org/10.1037/met0000769](https://doi.org/10.1037/met0000769).
