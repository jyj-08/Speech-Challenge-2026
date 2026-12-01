"""Data loader module for speech dataset downloading and initial loading."""

import os
from typing import List, Optional, Union
from datasets import Audio, Dataset, load_dataset


def _normalize_subset_arg(subset: Optional[str]) -> Optional[str]:
    """Normalize empty/null subset strings to None."""
    if subset is None:
        return None
    cleaned = str(subset).strip()
    if cleaned.lower() in ("", "none", "null"):
        return None
    return cleaned


def _is_torchcodec_working() -> bool:
    """Return True if torchcodec native shared libraries load successfully."""
    try:
        import datasets.config as ds_cfg

        if not getattr(ds_cfg, "TORCHCODEC_AVAILABLE", False):
            return True  # Older datasets versions do not rely on torchcodec
        from torchcodec._internally_replaced_utils import load_core_libraries

        load_core_libraries()
        return True
    except Exception:
        return False


def _standardize_dataset_schema(
    dataset: Dataset,
    sampling_rate: Optional[int] = 16000,
) -> Dataset:
    """Ensure standard 'audio' (cast to target sampling_rate) and 'text' columns exist.

    Automatically falls back to Audio(decode=False) when torchcodec native libraries
    are unavailable (e.g., Windows without FFmpeg shared DLLs) so downstream
    preprocessing can decode safely via soundfile.
    """
    column_names = getattr(dataset, "column_names", [])

    # Map common transcript column aliases to 'text' if needed
    if "text" not in column_names:
        for alias in ("sentence", "transcription", "transcript", "normalized_text"):
            if alias in column_names:
                dataset = dataset.rename_column(alias, "text")
                column_names = dataset.column_names
                break

    if "audio" not in column_names or "text" not in column_names:
        raise ValueError(
            f"Dataset must contain 'audio' and 'text' columns. Found: {column_names}"
        )

    use_decode = _is_torchcodec_working()
    if not use_decode:
        print(
            "[INFO] torchcodec native libraries unavailable; "
            "using Audio(decode=False) with soundfile fallback."
        )

    target_sr = sampling_rate if (sampling_rate is not None and sampling_rate > 0) else None
    dataset = dataset.cast_column(
        "audio", Audio(sampling_rate=target_sr, decode=use_decode)
    )

    return dataset


def load_speech_dataset(
    dataset_name: str = "openslr/librispeech_asr",
    subset: Optional[str] = "clean",
    split: Optional[str] = "validation[:50]",
    data_files: Optional[Union[str, List[str]]] = None,
    cache_dir: Optional[str] = None,
    sampling_rate: Optional[int] = 16000,
) -> Dataset:
    """Download and load speech dataset from Hugging Face Datasets or local files.

    Supports Hugging Face hub datasets (e.g. 'openslr/librispeech_asr', 'kresnik/zeroth_korean')
    as well as local parquet/arrow/csv/json files, and casts audio to the target sampling rate.

    Args:
        dataset_name: Name of dataset on HF Hub or dataset format (e.g., 'parquet').
        subset: Dataset configuration or subset name (default: "clean", None for single-config datasets).
        split: Dataset split to load (e.g. "validation[:50]", "train[:50]", "test[:50]", None).
        data_files: Path or pattern to local data files (e.g. "data/raw/*.parquet").
        cache_dir: Optional directory to cache downloaded data.
        sampling_rate: Target audio sampling rate in Hz (default: 16000).

    Returns:
        Dataset: Loaded and schema-standardized Hugging Face Dataset instance.
    """
    normalized_subset = _normalize_subset_arg(subset)

    # If data_files is provided, load local files directly
    if data_files is not None:
        print(f"Loading local dataset files from: {data_files}...")
        fmt = "parquet" if (isinstance(data_files, str) and data_files.endswith(".parquet")) else dataset_name
        dataset = load_dataset(fmt, data_files=data_files, split=split or "train", cache_dir=cache_dir)
        dataset = _standardize_dataset_schema(dataset, sampling_rate=sampling_rate)
        print(f"Local dataset successfully loaded. Number of samples: {len(dataset)}")
        return dataset

    # Check if dataset_name is a local path containing parquet files
    if os.path.exists(dataset_name) and (dataset_name.endswith(".parquet") or os.path.isdir(dataset_name)):
        print(f"Loading local dataset from path: {dataset_name}...")
        dataset = load_dataset("parquet", data_files=dataset_name, split=split or "train", cache_dir=cache_dir)
        dataset = _standardize_dataset_schema(dataset, sampling_rate=sampling_rate)
        print(f"Local dataset successfully loaded. Number of samples: {len(dataset)}")
        return dataset

    print(f"Loading dataset from HF Hub: {dataset_name} ({normalized_subset}) [{split}]...")
    if normalized_subset is not None:
        dataset = load_dataset(dataset_name, normalized_subset, split=split, cache_dir=cache_dir)
    else:
        dataset = load_dataset(dataset_name, split=split, cache_dir=cache_dir)

    dataset = _standardize_dataset_schema(dataset, sampling_rate=sampling_rate)
    print(f"Dataset successfully loaded. Number of samples: {len(dataset)}")
    return dataset


if __name__ == "__main__":
    # Test downloading and loading dataset
    sample_dataset = load_speech_dataset()
    print("First sample keys:", sample_dataset[0].keys())
    print("Sample text:", sample_dataset[0]["text"])
