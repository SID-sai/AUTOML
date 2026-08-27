import sys

# NOTE: datapreprocessing_copy.py reads sys.argv itself and runs the moment it's
# imported (it's not wrapped in a function). classification_model.py / model_regression.py /
# clustering_models.py each do `import datapreprocessing_copy as datapreprocessing` at
# the top of the file - so the moment we import ONE of those three below, preprocessing
# already happens automatically. automl.py itself never touches the CSV directly.

if len(sys.argv) != 3:
    print("Usage: python automl.py <dataset.csv> <classification|regression|clustering>")
    sys.exit(1)

task = sys.argv[2].lower()

if task == "classification":
    from classification_model import get_classification_models
    results = get_classification_models()

elif task == "regression":
    from model_regression import get_regression_models
    results = get_regression_models()

elif task == "clustering":
    from clustering_models import get_clustering_models
    results = get_clustering_models()

else:
    # this branch should rarely trigger since datapreprocessing_copy.py validates
    # the task too (during the import above) - kept here as a safety net for the
    # case where task is invalid BEFORE we even get to picking which file to import
    print("enter in this format: Usage: python automl.py <dataset.csv> <classification|regression|clustering>")
    sys.exit(1)

# ---------------------------------------------------------
# Final summary - each model file already prints its own detailed
# per-model output during training, this is just the end recap
# ---------------------------------------------------------
print("\n\n===== FINAL SUMMARY =====")
for model_name, info in results.items():
    print(f"\n{model_name}")
    for key, value in info.items():
        if key == "model":
            continue  # skip printing the raw sklearn object itself
        print(f"  {key}: {value}")
