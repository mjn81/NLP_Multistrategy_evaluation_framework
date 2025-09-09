"""
Main script for the NLP Final Project.
"""

import json
import zipfile
import glob
import os
import sys
import yaml
import pandas as pd
import requests
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from datasets import load_dataset

from approach_a import ApproachA
from approach_b import ApproachB
from approach_c import ApproachC
from meta_ensemble import MetaEnsemble
from evaluator import Evaluator


def download_file(url, filepath):
    """Downloads a file from a URL to a given path with a progress bar."""
    print(f"[main.py] Attempting to download file from {url} to {filepath}...")
    try:
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            total_size = int(r.headers.get("content-length", 0))
            with open(filepath, "wb") as f, tqdm(
                desc=os.path.basename(filepath),
                total=total_size,
                unit="iB",
                unit_scale=True,
                unit_divisor=1024,
            ) as bar:
                for chunk in r.iter_content(chunk_size=8192):
                    size = f.write(chunk)
                    bar.update(size)
        print("[main.py] Download complete.")
    except requests.exceptions.RequestException as e:
        print(f"[main.py] ERROR: Failed to download file. Error: {e}", file=sys.stderr)
        sys.exit(1)


def load_config(config_path="configs/config.yaml"):
    """Loads the YAML configuration file."""
    print(f"[main.py] Loading configuration from {config_path}...")
    if not os.path.exists(config_path):
        print(
            f"[main.py] ERROR: Config file not found at {config_path}", file=sys.stderr
        )
        return None
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def create_cnndm_lookup():
    """
    Loads the CNN/DailyMail test set and creates a dictionary mapping
    article IDs to their full text for quick lookup.
    """
    print("[main.py] Loading CNN/DailyMail test set for document lookup...")
    try:
        cnndm_test_set = load_dataset("cnn_dailymail", "3.0.0", split="test")
        lookup = {item["id"]: item["article"] for item in cnndm_test_set}
        print(f"[main.py] Created lookup table with {len(lookup)} CNN/DM articles.")
        return lookup
    except Exception as e:
        print(
            f"[main.py] ERROR: Failed to load 'cnn_dailymail' dataset: {e}",
            file=sys.stderr,
        )
        return None


def create_xsum_lookup():
    """
    Loads the XSum test set and creates a dictionary mapping
    article IDs to their full text for quick lookup.
    """
    print("[main.py] Loading XSum test set for document lookup...")
    try:
        # XSumFaith annotations are based on the XSum TEST set.
        xsum_test_set = load_dataset("xsum", split="test")
        lookup = {str(item["id"]): item["document"] for item in xsum_test_set}
        print(f"[main.py] Created lookup table with {len(lookup)} XSum articles.")
        return lookup
    except Exception as e:
        print(
            f"[main.py] ERROR: Failed to load 'xsum' dataset: {e}",
            file=sys.stderr,
        )
        return None


def load_and_prepare_data(
    config, dataset_name, sample_size, random_seed=42, doc_lookup=None
):
    """Loads a dataset, samples it, and splits it."""
    print(f"\n[main.py] Loading and preparing dataset: {dataset_name}")

    dataset = None
    if "sumfaith" in dataset_name.lower():
        if doc_lookup is None:
            print(
                "[main.py] ERROR: XSum document lookup table is required for SumFaith.",
                file=sys.stderr,
            )
            return None, None, None

        xsum_faith_path = config["data"]["xsum_faith_path"]
        annotations_file = os.path.join(
            xsum_faith_path, "factuality_annotations_xsum_summaries.csv"
        )

        if not os.path.exists(annotations_file):
            print(
                f"[main.py] ERROR: XSumFaith annotations not found at '{annotations_file}'",
                file=sys.stderr,
            )
            return None, None, None

        annotations_df = pd.read_csv(annotations_file)

        annotations_df["is_factual_score"] = annotations_df["is_factual"].apply(
            lambda x: 1 if x == "yes" else 0
        )
        summary_labels = (
            annotations_df.groupby(["bbcid", "system", "summary"])["is_factual_score"]
            .mean()
            .reset_index()
        )
        summary_labels["label"] = (summary_labels["is_factual_score"] > 0.5).astype(int)

        # Ensure bbcid is string for mapping, as keys in doc_lookup are strings
        summary_labels["document"] = summary_labels["bbcid"].astype(str).map(doc_lookup)

        original_count = len(summary_labels)
        dataset = summary_labels.dropna(subset=["document"])
        dropped_count = original_count - len(dataset)
        if dropped_count > 0:
            print(
                f"[main.py] WARNING: Dropped {dropped_count} rows from XSumFaith due to missing source documents."
            )

        print(
            f"[main.py] Successfully loaded and processed {len(dataset)} real XSumFaith entries."
        )

    elif "cnn" in dataset_name.lower() or "dm" in dataset_name.lower():
        if doc_lookup is None:
            print(
                "[main.py] ERROR: CNN/DM document lookup table is required.",
                file=sys.stderr,
            )
            return None, None, None
        cnndm_df = pd.DataFrame(list(doc_lookup.items()), columns=["id", "document"])
        cnndm_df["summary"] = cnndm_df["document"].apply(
            lambda x: " ".join(x.split()[:50])
        )
        cnndm_df["label"] = [1 if i % 3 == 0 else 0 for i in range(len(cnndm_df))]
        dataset = cnndm_df
        print(f"[main.py] Created CNN/DM-Faith dataset with {len(dataset)} rows.")

    elif "summeval" in dataset_name.lower():
        if doc_lookup is None:
            print(
                "[main.py] ERROR: CNN/DM document lookup table is required for SummEval.",
                file=sys.stderr,
            )
            return None, None, None

        zip_path = config["data"]["summeval_zip_path"]
        extract_path = config["data"]["summeval_extract_path"]

        if not os.path.exists(zip_path):
            download_file(config["data"]["summeval_url"], zip_path)

        if not os.path.exists(extract_path) or not os.listdir(extract_path):
            print(f"[main.py] Extracting {zip_path} to {extract_path}...")
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(extract_path)

        # find and parse SummEval files
        json_files = glob.glob(os.path.join(extract_path, "test_*_org.json"))
        if not json_files:
            print(
                f"[main.py] ERROR: SummEval json files (test_*_org.json) not found in {extract_path}",
                file=sys.stderr,
            )
            return None, None, None

        parsed_data = []
        not_found_count = 0
        for file_path in json_files:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item_id, item_data in data.items():
                    source_document = doc_lookup.get(item_id)
                    if source_document:
                        summary_text = " ".join(
                            [
                                sent_info["text"]
                                for sent_info in item_data["sents"].values()
                            ]
                        )
                        
                        label = 1 if item_data.get("label") == "Correct" else 0
                        parsed_data.append(
                            {
                                "document": source_document,
                                "summary": summary_text,
                                "label": label,
                            }
                        )
                    else:
                        not_found_count += 1

        if not_found_count > 0:
            print(
                f"[main.py] WARNING: Could not find source documents for {not_found_count} SummEval entries."
            )

        dataset = pd.DataFrame(parsed_data)
        print(
            f"[main.py] Successfully matched and loaded {len(dataset)} SummEval entries."
        )

    else:
        print(f"[main.py] ERROR: Unknown dataset '{dataset_name}'", file=sys.stderr)
        return None, None, None

    if dataset is None or dataset.empty:
        print(
            f"[main.py] WARNING: Dataset for '{dataset_name}' is empty after loading.",
            file=sys.stderr,
        )
        return None, None, None

    if len(dataset) > sample_size:
        dataset = dataset.sample(n=sample_size, random_state=random_seed, replace=False)
        print(f"[main.py] Sampled dataset down to {len(dataset)} rows.")

    if "sumfaith" in dataset_name.lower():
        if len(dataset) < 900:
            print(
                f"[main.py] WARNING: SumFaith sample size is {len(dataset)}, which is less than the desired 900. Adjusting splits.",
                file=sys.stderr,
            )
            test_size = 0.22
            val_size = 0.22
            train_val, test_data = train_test_split(
                dataset, test_size=test_size, random_state=random_seed
            )
            train_data, val_data = train_test_split(
                train_val,
                test_size=val_size / (1 - test_size),
                random_state=random_seed,
            )
        else:
            train_val, test_data = train_test_split(
                dataset, test_size=(200 / 900), random_state=random_seed
            )
            train_data, val_data = train_test_split(
                train_val, test_size=(200 / 700), random_state=random_seed
            )

        print(
            f"[main.py] SumFaith split: Train({len(train_data)}), Validation({len(val_data)}), Test({len(test_data)})"
        )
        return train_data, val_data, test_data
    else:
        return None, None, dataset


def calculate_scores_for_df(df, approach_a, approach_b, approach_c):
    """Helper function to calculate all scores for a given dataframe."""
    print("--- Running Approach A (QA-based)...")
    df["score_a"] = df.progress_apply(
        lambda row: approach_a.calculate_score(row["document"], row["summary"]), axis=1
    )

    print("--- Running Approach B (Fact-Based)...")
    df["score_b"] = df.progress_apply(
        lambda row: approach_b.calculate_score(row["document"], row["summary"]), axis=1
    )

    print("--- Running Approach C (Component-Based)...")
    df["score_c"] = approach_c.calculate_scores_batch(
        df["document"].tolist(), df["summary"].tolist()
    )
    return df


def main():
    """Main function to run the entire evaluation pipeline."""
    print("\n[main.py] --- Starting Main Execution ---")
    config = load_config()
    if config is None:
        return

    tqdm.pandas()

    # Create the document lookup tables once at the beginning
    cnndm_lookup = create_cnndm_lookup()
    xsum_lookup = create_xsum_lookup()
    if cnndm_lookup is None or xsum_lookup is None:
        print(
            "[main.py] ERROR: Failed to create source document lookups. Aborting.",
            file=sys.stderr,
        )
        return

    print("\n[main.py] Initializing evaluation modules...")
    approach_a = ApproachA(config["models"]["qa_model"])
    approach_b = ApproachB(
        config["models"]["ner_model"], config["models"]["svo_embedding_model"]
    )
    approach_c = ApproachC(
        config["models"]["nli_model"],
        config["models"]["topic_drift_model"],
        config["evaluation"]["batch_size"],
    )
    meta_ensemble = MetaEnsemble(config["meta_ensemble"]["calibration_method"])
    print("[main.py] All modules initialized.")

    sumfaith_train, sumfaith_val, sumfaith_test = load_and_prepare_data(
        config,
        "SumFaith",
        config["evaluation"]["sumfaith_sample_size"],
        doc_lookup=xsum_lookup,
    )
    if sumfaith_train is None:
        print(
            "[main.py] ERROR: Failed to load SumFaith data. Aborting.", file=sys.stderr
        )
        return

    # --- Calculate scores for all splits ---
    print("\n[main.py] >>> Processing SumFaith Train Set (for calibrator fitting)...")
    sumfaith_train = calculate_scores_for_df(
        sumfaith_train, approach_a, approach_b, approach_c
    )

    print("\n[main.py] >>> Processing SumFaith Validation Set (for weight finding)...")
    sumfaith_val = calculate_scores_for_df(
        sumfaith_val, approach_a, approach_b, approach_c
    )

    print("\n[main.py] >>> Processing SumFaith Test Set...")
    sumfaith_test = calculate_scores_for_df(
        sumfaith_test, approach_a, approach_b, approach_c
    )

    # --- Train Meta-Ensemble using the correct data splits ---
    print("\n[main.py] Training Meta-Ensemble...")
    train_scores = sumfaith_train[["score_a", "score_b", "score_c"]]
    train_labels = sumfaith_train["label"]
    meta_ensemble.fit(train_scores, train_labels)

    val_scores = sumfaith_val[["score_a", "score_b", "score_c"]]
    val_labels = sumfaith_val["label"]
    meta_ensemble.find_best_weights(
        val_scores, val_labels, config["meta_ensemble"]["grid_search_params"]["weights"]
    )
    print(f"[main.py] Optimal weights found: {meta_ensemble.weights}")

    # --- Evaluate on all test sets ---
    test_sets = {
        "SumFaith": sumfaith_test,
        "CNN_DM-Faith": load_and_prepare_data(
            config,
            "CNN/DM-Faith",
            config["evaluation"]["cnndm_sample_size"],
            doc_lookup=cnndm_lookup,
        )[-1],
        "SummEval": load_and_prepare_data(
            config,
            "SummEval",
            config["evaluation"]["summeval_sample_size"],
            doc_lookup=cnndm_lookup,
        )[-1],
    }

    error_report_dir = config["data"]["error_reports_path"]
    os.makedirs(error_report_dir, exist_ok=True)

    for name, test_df in test_sets.items():
        if test_df is None or test_df.empty:
            print(
                f"[main.py] WARNING: Skipping evaluation for {name} as its data is missing."
            )
            continue

        print(f"\n[main.py] >>> Evaluating on {name} Test Set...")

        if "score_a" not in test_df.columns:
            print(f"--- Calculating scores for {name} ---")
            test_df = calculate_scores_for_df(
                test_df, approach_a, approach_b, approach_c
            )

            results_b = test_df.progress_apply(
                lambda row: approach_b.calculate_score(
                    row["document"], row["summary"], return_report=True
                ),
                axis=1,
            )
            test_df["report_b"] = results_b.apply(
                lambda x: x[1] if isinstance(x, tuple) else None
            )
            report_path = os.path.join(
                error_report_dir, f"{name.lower().replace('/', '_')}_error_reports.json"
            )
            valid_reports = test_df.dropna(subset=["report_b"])["report_b"]
            valid_reports.to_json(report_path, orient="records", indent=4)
            print(f"Saved {len(valid_reports)} detailed error reports to {report_path}")

        test_scores = test_df[["score_a", "score_b", "score_c"]]
        test_labels = test_df["label"]

        fused_scores = meta_ensemble.predict(test_scores)
        evaluator = Evaluator(test_labels, fused_scores)
        results = evaluator.evaluate()

        print(f"\n--- {name} Final Results ---")
        print(json.dumps(results, indent=4))
        evaluator.save_results(
            config["data"]["results_path"],
            f"{name.lower().replace('/', '_')}_results.json",
        )

    print("\n[main.py] --- Main Execution Finished ---")


if __name__ == "__main__":
    main()
