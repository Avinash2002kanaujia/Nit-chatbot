from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
SCRAPED_DATA_DIR = APP_DIR / "scraped_data"
PROJECT_DATA_SCRAPED_DIR = PROJECT_ROOT / "data" / "scraped_data"


def ensure_scraped_data_dir() -> Path:
    SCRAPED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    return SCRAPED_DATA_DIR


def scraped_data_path(filename: str) -> Path:
    return SCRAPED_DATA_DIR / filename


def legacy_scraped_data_path(filename: str) -> Path:
    return APP_DIR / filename


def project_data_scraped_path(filename: str) -> Path:
    return PROJECT_DATA_SCRAPED_DIR / filename


def project_data_path(filename: str) -> Path:
    return (PROJECT_ROOT / "data") / filename


def resolve_scraped_data_path(filename: str) -> Path:
    candidates = [
        scraped_data_path(filename),
        project_data_scraped_path(filename),
        legacy_scraped_data_path(filename),
        project_data_path(filename),
    ]

    for path in candidates:
        if path.exists():
            return path

    # Keep the modern app-local location as the default target.
    return candidates[0]