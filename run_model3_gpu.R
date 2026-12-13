# Question 4 — Few-Shot Next-Token Logit Scoring
# Execute from the directory containing the Quarto document and CSV files.

qmd <- readLines("BOISDUR_exercise7_complet.qmd", warn = FALSE)

run_chunk <- function(label) {
  start <- which(trimws(qmd) == paste0("#| label: ", label))
  stopifnot(length(start) == 1L)
  end <- which(seq_along(qmd) > start & grepl("^```", trimws(qmd)))[1]
  stopifnot(!is.na(end), trimws(qmd[end]) == "```")
  cat("\nExecuting:", label, "\n")
  flush.console()
  eval(parse(text = qmd[seq.int(start + 1L, end - 1L)]), envir = .GlobalEnv)
}

# Environment and device configuration
for (label in c(
  "environment-configuration",
  "install-pacman-if-necessary",
  "load-required-r-packages",
  "declare-python-dependencies",
  "python-environment-and-device-configuration"
)) run_chunk(label)

stopifnot(isTRUE(torch$cuda$is_available()), isTRUE(use_gpu))
cat("GPU:", torch$cuda$get_device_name(0L), "\n")
print(torch$tensor(c(1, 2, 3), device = "cuda")$sum()$item())

# Restore the original samples and verify the saved zero-shot evaluation sample
for (label in c(
  "data-import-and-preparation",
  "selection-of-few-shot-exemplars",
  "stratified-test-set-sampling",
  "creation-of-a-stratified-pilot-sample",
  "selection-of-pilot-articles-for-batch-testing",
  "independent-pilot-sample-selection",
  "definition-of-classification-categories"
)) run_chunk(label)

saved <- read_csv("exercise7_model2_results.csv", show_col_types = FALSE)
stopifnot(
  nrow(test_data) == 600L,
  nrow(saved) == 600L,
  !anyDuplicated(saved$row_id),
  setequal(saved$row_id, test_data$row_id),
  all(saved$label == as.character(test_data$label[match(saved$row_id, test_data$row_id)]))
)
cat("Original evaluation sample verified.\n")

# Load Qwen on the GPU and restore the selected few-shot prompt
for (label in c(
  "loading-the-pre-trained-decoder-model",
  "formatting-the-prompt-for-qwen",
  "definition-of-alternative-class-labels",
  "verification-of-alternative-token-ids",
  "compact-zero-shot-prompt-development",
  "development-of-few-shot-prompt",
  "prefix-caching-function",
  "initialization-of-few-shot-prefix-cache",
  "cached-few-shot-inference"
)) run_chunk(label)

cat("Model device and precision:\n")
print(model$device)
print(model$dtype)
stopifnot(all(lengths(alternative_token_ids) == 1L))

# Small GPU inference test before starting the full evaluation
cat("\nGPU pilot test\n")
print(system.time({pilot_scores <- predict_few_shot_cached(pilot_validation$text)}))
stopifnot(nrow(pilot_scores) == nrow(pilot_validation), ncol(pilot_scores) == 4L,
          all(is.finite(pilot_scores)))
print(tibble::tibble(label = pilot_validation$label,
                     prediction = class_labels[max.col(pilot_scores, ties.method = "first")]))

# Use a distinct GPU checkpoint to keep any CPU checkpoint untouched.
few_shot_batch_size <- 8L
few_shot_checkpoint_file <- "exercise7_few_shot_gpu_checkpoint.rds"
few_shot_indices <- split(seq_len(nrow(test_data)), ceiling(seq_len(nrow(test_data)) / few_shot_batch_size))
if (file.exists(few_shot_checkpoint_file)) {
  checkpoint <- readRDS(few_shot_checkpoint_file)
  stopifnot(identical(checkpoint$test_data, test_data),
            !anyDuplicated(checkpoint$results$row_id),
            all(checkpoint$results$row_id %in% test_data$row_id))
  model3_results <- checkpoint$results
} else {
  model3_results <- tibble::tibble(row_id = integer())
}
cat("GPU articles already classified:", nrow(model3_results), "/ 600\n")

run_chunk("cached-few-shot-batch-classification")
stopifnot(nrow(model3_results) == 600L, !anyDuplicated(model3_results$row_id),
          setequal(model3_results$row_id, test_data$row_id))
run_chunk("saving-few-shot-predictions")
cat("\nMODEL 3 GPU COMPLETED\n")
