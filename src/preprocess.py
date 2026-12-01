"""Audio preprocessing, text normalization, and augmentation pipeline module.

Includes tactical radio degradation simulation (narrowband filtering + Gaussian noise),
language-aware text normalization (English / Korean), and Hugging Face Whisper feature
extraction and batch collation.
Robust against dict, torchcodec AudioDecoder, and Audio(decode=False) bytes/path payloads.
"""

from dataclasses import dataclass
import io
import os
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import soundfile as sf
import torch
import torchaudio
from audiomentations import Compose, AddGaussianSNR
from datasets import Audio, Dataset, Features, Sequence, Value


def is_korean_language(language: Optional[str]) -> bool:
    """Return True if the target language setting indicates Korean."""
    if not language:
        return False
    return language.strip().lower() in ("korean", "ko")


def normalize_transcript(text: str, language: Optional[str] = None) -> str:
    """Normalize ASR transcript text according to target language.

    - Korean: keeps Hangul syllables/jamo, digits, and single spaces only.
    - English / default: strips outer whitespace, collapses spaces, and converts to uppercase.
    """
    if text is None:
        return ""
    cleaned = str(text)
    if is_korean_language(language):
        cleaned = re.sub(r"[^가-힣ㄱ-ㅎㅏ-ㅣ0-9\s]", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    cleaned = re.sub(r"\s+", " ", cleaned).strip().upper()
    return cleaned


def normalize_for_cer(text: str, language: Optional[str] = None) -> str:
    """Normalize text for space- and punctuation-insensitive CER evaluation.

    Removes all punctuation and whitespace so Korean spacing variance does not
    penalize Character Error Rate (Normalized CER).
    """
    if text is None:
        return ""
    base = normalize_transcript(text, language=language)
    if not is_korean_language(language):
        base = re.sub(r"[^A-Z0-9\s]", "", base)
    return re.sub(r"\s+", "", base)


def decode_audio_bytes_or_path(
    raw_bytes: Optional[bytes] = None,
    audio_path: Optional[str] = None,
    target_sr: Optional[int] = 16000,
) -> Tuple[np.ndarray, int]:
    """Decode encoded audio bytes or a local file path via soundfile and resample if needed."""
    if raw_bytes is not None:
        audio_array, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    elif audio_path and os.path.exists(audio_path):
        audio_array, sr = sf.read(audio_path, dtype="float32")
    else:
        raise ValueError(
            f"Cannot decode audio: neither valid 'bytes' nor existing 'path' provided (path={audio_path!r})."
        )

    if audio_array.ndim > 1:
        audio_array = np.mean(audio_array, axis=1)

    if target_sr is not None and target_sr > 0 and sr != target_sr:
        tensor_wav = torch.from_numpy(np.asarray(audio_array, dtype=np.float32)).unsqueeze(0)
        audio_array = (
            torchaudio.functional.resample(tensor_wav, orig_freq=sr, new_freq=target_sr)
            .squeeze(0)
            .numpy()
        )
        sr = target_sr

    return np.asarray(audio_array, dtype=np.float32), int(sr)


def _safe_get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Safely read a key or attribute from dict-like or custom objects without .get()."""
    try:
        return obj[key]
    except (KeyError, AttributeError, TypeError):
        return getattr(obj, key, default)


def extract_audio_array_and_sr(
    audio_data: Any, default_sr: int = 16000
) -> Tuple[Any, int, str]:
    """Safely extract (array, sampling_rate, path) from dict, AudioDecoder, or raw bytes."""
    audio_array = _safe_get_field(audio_data, "array", None)
    sample_rate = _safe_get_field(audio_data, "sampling_rate", default_sr)
    audio_path = _safe_get_field(audio_data, "path", "") or ""

    if audio_array is not None:
        return np.asarray(audio_array, dtype=np.float32), int(sample_rate), str(audio_path)

    raw_bytes = _safe_get_field(audio_data, "bytes", None)
    decoded_array, decoded_sr = decode_audio_bytes_or_path(
        raw_bytes=raw_bytes,
        audio_path=audio_path,
        target_sr=default_sr,
    )
    return decoded_array, decoded_sr, str(audio_path)


class TacticalAudioDegrader:
    """Simulates extreme tactical battlefield communication audio degradation.

    Applies:
    1. Bandpass biquad filter (narrowband radio simulation, e.g., 300Hz ~ 2500Hz).
    2. Additive Gaussian SNR noise via audiomentations.
    """

    def __init__(
        self,
        min_snr_db: float = -5.0,
        max_snr_db: float = 0.0,
        central_freq: float = 1400.0,
        q: float = 0.707,
    ):
        self.central_freq = central_freq
        self.q = q
        self.pipeline = Compose([
            AddGaussianSNR(min_snr_db=min_snr_db, max_snr_db=max_snr_db, p=1.0)
        ])

    def degrade_audio(self, audio_array: np.ndarray, sample_rate: int) -> np.ndarray:
        """Apply tactical degradation to a single audio numpy array."""
        # Step 1: Bandpass biquad filtering for narrowband radio simulation
        tensor_audio = torch.tensor(audio_array).unsqueeze(0).to(torch.float32)
        narrowband_audio = torchaudio.functional.bandpass_biquad(
            tensor_audio, sample_rate=sample_rate, central_freq=self.central_freq, Q=self.q
        )

        # Step 2: Gaussian noise mixup
        narrowband_np = narrowband_audio.squeeze().cpu().numpy()
        noisy_audio = self.pipeline(samples=narrowband_np, sample_rate=sample_rate)
        return noisy_audio

    def __call__(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Apply degradation to a single batch dict from a Hugging Face Dataset.

        Safely handles dictionary, torchcodec AudioDecoder, and Audio(decode=False) representations.
        """
        audio_array, sample_rate, audio_path = extract_audio_array_and_sr(batch["audio"])
        noisy_audio = self.degrade_audio(audio_array, sample_rate)

        batch["audio"] = {
            "array": noisy_audio,
            "sampling_rate": sample_rate,
            "path": audio_path,
        }
        return batch

    def transform_dataset(self, dataset: Dataset, num_proc: Optional[int] = None) -> Dataset:
        """Map degradation over an entire dataset."""
        print("Applying tactical degradation (narrowband filter + noise) to dataset...")
        map_kwargs: Dict[str, Any] = {"num_proc": num_proc}

        # When dataset uses Audio(decode=False) fallback, store degraded float32 arrays
        # directly in Arrow to avoid invoking torchcodec's AudioEncoder during .map().
        audio_feat = dataset.features.get("audio") if hasattr(dataset, "features") else None
        if isinstance(audio_feat, Audio) and not audio_feat.decode:
            new_features = dataset.features.copy()
            new_features["audio"] = Features({
                "array": Sequence(Value("float32")),
                "sampling_rate": Value("int64"),
                "path": Value("string"),
            })
            map_kwargs["features"] = new_features

        degraded = dataset.map(self.__call__, **map_kwargs)
        print("Tactical dataset construction completed!")
        return degraded


def prepare_dataset_for_whisper(
    dataset: Dataset,
    processor: Any,
    remove_columns: bool = True,
    num_proc: Optional[int] = None,
    language: Optional[str] = None,
    task: str = "transcribe",
    normalize_text: bool = True,
) -> Dataset:
    """Preprocess dataset for Whisper: converts audio to log-mel spectrogram and text to token IDs.

    Args:
        dataset: Input audio dataset.
        processor: WhisperProcessor instance.
        remove_columns: Whether to remove original dataset columns.
        num_proc: Number of processes for parallel mapping.
        language: Target language (e.g., "Korean", "English") for tokenizer prefix & normalization.
        task: Whisper task (e.g., "transcribe").
        normalize_text: Whether to normalize target transcripts before tokenization.

    Returns:
        Dataset: Processed dataset ready for Seq2SeqTrainer.
    """
    if language and hasattr(processor, "tokenizer"):
        if hasattr(processor.tokenizer, "set_prefix_tokens"):
            processor.tokenizer.set_prefix_tokens(language=language.lower(), task=task)

    def _prepare(batch):
        audio_array, sample_rate, _ = extract_audio_array_and_sr(batch["audio"])
        text = batch["text"]
        if normalize_text:
            text = normalize_transcript(text, language=language)

        batch["input_features"] = processor.feature_extractor(
            audio_array, sampling_rate=sample_rate
        ).input_features[0]
        batch["labels"] = processor.tokenizer(text).input_ids
        return batch

    columns_to_remove = dataset.column_names if remove_columns else None
    print("Preparing dataset (Mel-spectrogram & Token IDs) for Whisper...")
    prepared = dataset.map(_prepare, remove_columns=columns_to_remove, num_proc=num_proc)
    return prepared


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Data collator for Whisper Speech-to-Text Seq2Seq models.

    Handles different lengths of input log-Mel spectrograms and output token sequences,
    padding them dynamically to batch maximum length and masking padded tokens with -100.
    """

    processor: Any

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Mask padding in labels with -100 so it is ignored by CrossEntropyLoss
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        # If bos token is prepended in both encoder and decoder, strip leading bos
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch
