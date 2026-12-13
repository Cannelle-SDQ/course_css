# Question 5 — Few-Shot Chain-of-Thought (two-stage classification)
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

# Load Qwen on GPU and restore the final two-stage CoT pipeline.
for (label in c(
  "construction-of-chain-of-thought-rationales",
  "loading-the-pre-trained-decoder-model",
  "formatting-the-prompt-for-qwen",
  "definition-of-alternative-class-labels",
  "verification-of-alternative-token-ids",
  "prefix-caching-function",
  "shortening-demonstration-rationales",
  "revised-chain-of-thought-prompt",
  "initialization-of-cot-prefix-cache",
  "generation-of-short-rationales",
  "classification-conditional-on-rationales"
)) run_chunk(label)

cat("Model device and precision:\n")
print(model$device)
print(model$dtype)
stopifnot(all(lengths(alternative_token_ids) == 1L))

# Check the controlled CoT pipeline on the independent pilot sample.
cat("\nGPU CoT pilot test\n")
print(system.time({
  pilot_predictions <- predict_cot_two_stage(pilot_validation$text, max_new_tokens = 16L)
}))
stopifnot(nrow(pilot_predictions) == nrow(pilot_validation),
          any(!is.na(pilot_predictions$prediction_m4)))
print(bind_cols(pilot_validation |> select(row_id, label), pilot_predictions) |>
        select(row_id, label, prediction_m4, rationale, rationale_hit_limit), width = Inf)

# Keep any CPU checkpoint and the other models' files untouched.
cot_batch_size <- 8L
cot_checkpoint_file <- "exercise7_cot_gpu_checkpoint.rds"
cot_indices <- split(seq_len(nrow(test_data)), ceiling(seq_len(nrow(test_data)) / cot_batch_size))
if (file.exists(cot_checkpoint_file)) {
  checkpoint <- readRDS(cot_checkpoint_file)
  stopifnot(identical(checkpoint$test_data, test_data),
            !anyDuplicated(checkpoint$results$row_id),
            all(checkpoint$results$row_id %in% test_data$row_id))
  model4_results <- checkpoint$results
} else {
  model4_results <- tibble::tibble(row_id = integer())
}
cat("GPU CoT articles already classified:", nrow(model4_results), "/ 600\n")

run_chunk("cached-cot-batch-classification")
stopifnot(nrow(model4_results) == 600L, !anyDuplicated(model4_results$row_id),
          setequal(model4_results$row_id, test_data$row_id))
run_chunk("saving-cot-predictions")
run_chunk("evaluation-of-rationale-completeness")
cat("\nMODEL 4 GPU COMPLETED\n")
