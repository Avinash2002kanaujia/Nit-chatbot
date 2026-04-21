import argparse
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


TITLE_PATTERN = re.compile(r"\b(dr|prof|professor|mr|mrs|ms|miss)\.?\b", re.IGNORECASE)
NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")
MULTISPACE_PATTERN = re.compile(r"\s+")


def normalize_text(value: str) -> str:
    text = (value or "").lower()
    text = TITLE_PATTERN.sub(" ", text)
    text = NON_ALNUM_PATTERN.sub(" ", text)
    text = MULTISPACE_PATTERN.sub(" ", text).strip()
    return text


def safe_str(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def load_image_index(images_dir: Path):
    image_index = {}
    for path in images_dir.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        image_index[path.stem.upper()] = path.name
    return image_index


def build_faculty_lookup(images_dir: Path):
    mapping_path = images_dir / "faculty_name_code_map.json"
    details_path = images_dir / "faculty_details.json"

    with mapping_path.open("r", encoding="utf-8") as f:
        name_code_map = json.load(f)

    details_by_code = {}
    if details_path.exists():
        with details_path.open("r", encoding="utf-8") as f:
            for rec in json.load(f):
                code = safe_str(rec.get("faculty_code")).upper()
                if not code:
                    continue
                details_by_code[code] = {
                    "department": safe_str(rec.get("department")),
                    "designation": safe_str(rec.get("designation")),
                }

    # Longest normalized name first to avoid partial-short-name mismatches.
    normalized_names = []
    for raw_name, code in name_code_map.items():
        code = safe_str(code).upper()
        norm = normalize_text(raw_name)
        if not norm or not code:
            continue
        normalized_names.append((norm, raw_name, code))

    normalized_names.sort(key=lambda x: len(x[0]), reverse=True)
    return normalized_names, details_by_code


def ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    needed = ["Has_Image", "Image_URL", "Faculty_Code", "Department", "Designation"]
    for col in needed:
        if col not in df.columns:
            df[col] = ""
    return df


def map_row_to_faculty(row, normalized_names, details_by_code):
    query = safe_str(row.get("Query", ""))
    gt = safe_str(row.get("Ground_Truth", "")) or safe_str(row.get("Ground Truth", ""))
    searchable = normalize_text(f"{query} {gt}")

    existing_code = safe_str(row.get("Faculty_Code", "")).upper()
    if existing_code:
        details = details_by_code.get(existing_code, {})
        return existing_code, details

    for norm_name, _raw_name, code in normalized_names:
        if norm_name and norm_name in searchable:
            details = details_by_code.get(code, {})
            return code, details

    return "", {}


def stratify_values(df: pd.DataFrame):
    for col in ["Category", "Sub_Category", "Language", "Intent"]:
        if col in df.columns:
            series = df[col].fillna("Unknown").astype(str)
            counts = series.value_counts(dropna=False)
            if series.nunique() >= 2 and counts.min() >= 2:
                return series, col
    return None, None


def main():
    parser = argparse.ArgumentParser(description="Map CSV rows to faculty images and create 80/20 split")
    parser.add_argument(
        "--input-csv",
        default=str((Path(__file__).parent.parent / "data" / "nit_jsr_chatbot_dataset.csv").resolve()),
    )
    parser.add_argument(
        "--images-dir",
        default=str((Path(__file__).parent.parent / "data" / "faculty_images").resolve()),
    )
    parser.add_argument(
        "--mapped-csv",
        default=str((Path(__file__).parent.parent / "data" / "nit_jsr_chatbot_dataset_mapped.csv").resolve()),
    )
    parser.add_argument(
        "--train-csv",
        default=str((Path(__file__).parent.parent / "data" / "split_train_80_20.csv").resolve()),
    )
    parser.add_argument(
        "--test-csv",
        default=str((Path(__file__).parent.parent / "data" / "split_test_80_20.csv").resolve()),
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)

    args = parser.parse_args()

    input_csv = Path(args.input_csv)
    images_dir = Path(args.images_dir)
    mapped_csv = Path(args.mapped_csv)
    train_csv = Path(args.train_csv)
    test_csv = Path(args.test_csv)

    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    df = pd.read_csv(input_csv)
    df = ensure_columns(df)

    normalized_names, details_by_code = build_faculty_lookup(images_dir)
    image_index = load_image_index(images_dir)

    rows_with_code = 0
    rows_with_image = 0
    inferred_code_count = 0

    for idx in range(len(df)):
        row = df.iloc[idx]
        original_code = safe_str(row.get("Faculty_Code", "")).upper()
        code, details = map_row_to_faculty(row, normalized_names, details_by_code)

        if code:
            if not original_code:
                inferred_code_count += 1
            df.at[idx, "Faculty_Code"] = code
            rows_with_code += 1

            image_file = image_index.get(code, "")
            if image_file:
                df.at[idx, "Has_Image"] = "Yes"
                df.at[idx, "Image_URL"] = image_file
                rows_with_image += 1
            else:
                # Keep code but mark missing local image.
                df.at[idx, "Has_Image"] = "No"
                if not safe_str(df.at[idx, "Image_URL"]):
                    df.at[idx, "Image_URL"] = ""

            if details:
                if not safe_str(df.at[idx, "Department"]) and details.get("department"):
                    df.at[idx, "Department"] = details["department"]
                if not safe_str(df.at[idx, "Designation"]) and details.get("designation"):
                    df.at[idx, "Designation"] = details["designation"]
        else:
            if safe_str(df.at[idx, "Has_Image"]).lower() not in {"yes", "no"}:
                df.at[idx, "Has_Image"] = "No"

    mapped_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(mapped_csv, index=False, encoding="utf-8")

    stratify_series, stratify_col = stratify_values(df)
    train_df, test_df = train_test_split(
        df,
        test_size=args.test_size,
        random_state=args.random_state,
        shuffle=True,
        stratify=stratify_series,
    )

    train_csv.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(train_csv, index=False, encoding="utf-8")
    test_df.to_csv(test_csv, index=False, encoding="utf-8")

    print("Dataset preparation complete")
    print(f"Input rows: {len(df)}")
    print(f"Rows with faculty code: {rows_with_code}")
    print(f"Rows with mapped image file: {rows_with_image}")
    print(f"Rows where code inferred from text: {inferred_code_count}")
    print(f"Mapped CSV: {mapped_csv}")
    print(f"Train CSV ({len(train_df)} rows): {train_csv}")
    print(f"Test CSV ({len(test_df)} rows): {test_csv}")
    print(f"Stratified by: {stratify_col if stratify_col else 'None'}")


if __name__ == "__main__":
    main()
