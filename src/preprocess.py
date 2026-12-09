"""Audio preprocessing, text normalization, and augmentation pipeline module.

Includes tactical radio degradation simulation (narrowband filtering + Gaussian noise),
language-aware text normalization (English / Korean), Hugging Face Whisper & Qwen3-ASR
feature extraction, batch collation, and Qwen3-ASR output parsing.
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


def canonicalize_language_name(language: Optional[str]) -> Optional[str]:
    """Normalize language string to Qwen3-ASR canonical name (e.g. 'ko' -> 'Korean')."""
    if not language:
        return None
    s = str(language).strip()
    if not s:
        return None
    low = s.lower()
    if low in ("ko", "korean"):
        return "Korean"
    if low in ("en", "english"):
        return "English"
    return s[:1].upper() + s[1:].lower()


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


def parse_qwen3_asr_output(raw_text: Optional[str]) -> str:
    """Extract pure transcription text from Qwen3-ASR raw decoded output.

    Strips chat-template wrappers (e.g. 'assistant\\n'), special tags ('<|im_end|>'),
    and Qwen3-ASR metadata prefixes ('language Korean<asr_text>...').
    """
    if raw_text is None:
        return ""
    text = str(raw_text).strip()
    if not text:
        return ""

    for tok in ("<|im_end|>", "<|endoftext|>"):
        text = text.replace(tok, "")
    text = text.strip()

    if "assistant\n" in text:
        text = text.split("assistant\n", 1)[-1].strip()

    marker = "<asr_text>"
    if marker in text:
        prefix, transcription = text.split(marker, 1)
        if prefix.strip().lower() == "language none" and not transcription.strip():
            return ""
        return transcription.strip()

    # Handle case where only leading "language <Lang>" metadata line appeared
    text = re.sub(r"^language\s+[A-Za-z]+\s*", "", text, flags=re.IGNORECASE)
    return text.strip()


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


def generate_pink_noise(num_samples: int) -> np.ndarray:
    """Generate 1/f pink noise normalized to unit standard deviation."""
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    white = np.random.randn(num_samples).astype(np.float64)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(num_samples, d=1.0)
    scale = np.zeros_like(freqs)
    nonzero = freqs > 0
    scale[nonzero] = 1.0 / np.sqrt(freqs[nonzero])
    pink = np.fft.irfft(spectrum * scale, n=num_samples)
    std = float(np.std(pink))
    if std > 1e-8:
        pink = pink / std
    return pink.astype(np.float32)


class TacticalAudioDegrader:
    """Simulates extreme tactical battlefield communication audio degradation.

    Applies:
    1. Bandpass biquad filter (narrowband radio simulation, e.g., 300Hz ~ 2500Hz).
    2. Additive SNR noise ('white' AWGN, 'pink' 1/f noise, or 'mixed').
    3. Optional post-noise bandpass filtering to attenuate >3kHz energy (roll-off).
    """

    VALID_NOISE_TYPES = ("white", "pink", "mixed")

    def __init__(
        self,
        min_snr_db: float = -5.0,
        max_snr_db: float = 0.0,
        central_freq: float = 1400.0,
        q: float = 0.707,
        noise_type: str = "white",
        post_filter: bool = False,
        enable_augmentation: bool = True,
    ):
        normalized_noise = str(noise_type or "white").strip().lower()
        if normalized_noise not in self.VALID_NOISE_TYPES:
            raise ValueError(
                f"Unsupported noise_type '{noise_type}'. Choose from {self.VALID_NOISE_TYPES}."
            )
        self.min_snr_db = float(min_snr_db)
        self.max_snr_db = float(max_snr_db)
        self.central_freq = float(central_freq)
        self.q = float(q)
        self.noise_type = normalized_noise
        self.post_filter = bool(post_filter)
        self.enable_augmentation = bool(enable_augmentation)
        self.pipeline = Compose([
            AddGaussianSNR(min_snr_db=min_snr_db, max_snr_db=max_snr_db, p=1.0)
        ])

    def _apply_bandpass(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        """Apply 2nd-order narrowband biquad filter to 1D numpy waveform."""
        tensor_audio = torch.tensor(samples, dtype=torch.float32).unsqueeze(0)
        filtered = torchaudio.functional.bandpass_biquad(
            tensor_audio,
            sample_rate=sample_rate,
            central_freq=self.central_freq,
            Q=self.q,
        )
        return filtered.squeeze(0).cpu().numpy().astype(np.float32)

    def mix_noise(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        """Mix configured noise ('white', 'pink', or 'mixed') at target SNR dB."""
        audio_np = np.asarray(samples, dtype=np.float32)
        if self.noise_type == "white":
            return np.asarray(
                self.pipeline(samples=audio_np, sample_rate=sample_rate), dtype=np.float32
            )

        sig_rms = float(np.sqrt(np.mean(audio_np ** 2)))
        if sig_rms <= 1e-8 or len(audio_np) == 0:
            return audio_np

        if self.max_snr_db > self.min_snr_db:
            snr_db = float(np.random.uniform(self.min_snr_db, self.max_snr_db))
        else:
            snr_db = float(self.min_snr_db)

        if self.noise_type == "pink":
            unit_noise = generate_pink_noise(len(audio_np))
        else:  # "mixed": 1/f low-freq rumble + broadband static hiss
            pink = generate_pink_noise(len(audio_np))
            white = np.random.randn(len(audio_np)).astype(np.float32)
            unit_noise = 0.7 * pink + 0.3 * white
            std = float(np.std(unit_noise))
            if std > 1e-8:
                unit_noise = unit_noise / std

        target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        scaled_noise = unit_noise * (target_noise_rms / (float(np.sqrt(np.mean(unit_noise ** 2))) + 1e-8))
        return (audio_np + scaled_noise).astype(np.float32)

    def degrade_audio(self, audio_array: np.ndarray, sample_rate: int) -> np.ndarray:
        """Apply tactical degradation to a single audio numpy array.

        When `enable_augmentation=False`, returns a float32 copy of the clean waveform untouched.
        """
        clean_np = np.asarray(audio_array, dtype=np.float32)
        if not self.enable_augmentation:
            return clean_np.copy()

        narrowband_np = self._apply_bandpass(clean_np, sample_rate=sample_rate)
        noisy_audio = self.mix_noise(narrowband_np, sample_rate=sample_rate)
        if self.post_filter:
            noisy_audio = self._apply_bandpass(noisy_audio, sample_rate=sample_rate)
        return np.asarray(noisy_audio, dtype=np.float32)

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
    """Preprocess dataset for Whisper: converts audio to log-mel spectrogram and text to token IDs."""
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


def build_qwen3_asr_prefix(
    processor: Any,
    language: Optional[str] = "Korean",
    prompt: str = "",
) -> str:
    """Build Qwen3-ASR chat-template prefix up to 'language <Lang><asr_text>'."""
    messages = [
        {"role": "system", "content": prompt or ""},
        {"role": "user", "content": [{"type": "audio", "audio": None}]},
    ]
    prefix_text = processor.apply_chat_template(
        [messages], add_generation_prompt=True, tokenize=False
    )[0]
    canonical_lang = canonicalize_language_name(language)
    if canonical_lang:
        prefix_text = f"{prefix_text}language {canonical_lang}<asr_text>"
    return prefix_text


def prepare_dataset_for_qwen3_asr(
    dataset: Dataset,
    processor: Any,
    language: Optional[str] = "Korean",
    normalize_text: bool = True,
    prompt: str = "",
    num_proc: Optional[int] = None,
) -> Dataset:
    """Prepare dataset with chat-template prefix and normalized target_text for Qwen3-ASR SFT."""
    prefix_text = build_qwen3_asr_prefix(processor, language=language, prompt=prompt)

    def _prepare(batch):
        text = batch["text"]
        if normalize_text:
            text = normalize_transcript(text, language=language)
        return {
            "target_text": text,
            "prefix_text": prefix_text,
        }

    columns_to_remove = [c for c in dataset.column_names if c != "audio"]
    print("Preparing dataset (Chat prompt & normalized targets) for Qwen3-ASR...")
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


@dataclass
class DataCollatorForQwen3ASRFinetuning:
    """Data collator for Qwen3-ASR causal Speech-LLM supervised fine-tuning.

    Right-pads both prefix+target and prefix-only sequences through Qwen3ASRProcessor
    so prompt, audio placeholder tokens, and padding tokens are cleanly masked with -100.
    """

    processor: Any
    sampling_rate: int = 16000

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        audios: List[np.ndarray] = []
        prefix_texts: List[str] = []
        full_texts: List[str] = []

        eos = getattr(self.processor.tokenizer, "eos_token", None) or "<|im_end|>"
        for feat in features:
            audio_array, _, _ = extract_audio_array_and_sr(
                feat["audio"], default_sr=self.sampling_rate
            )
            audios.append(np.asarray(audio_array, dtype=np.float32))
            pfx = feat["prefix_text"]
            tgt = feat["target_text"]
            prefix_texts.append(pfx)
            full_texts.append(f"{pfx}{tgt}{eos}")

        full_inputs = self.processor(
            text=full_texts,
            audio=audios,
            padding=True,
            padding_side="right",
            truncation=False,
            return_tensors="pt",
        )
        prefix_inputs = self.processor(
            text=prefix_texts,
            audio=audios,
            padding=True,
            padding_side="right",
            truncation=False,
            return_tensors="pt",
        )

        prefix_lens = prefix_inputs["attention_mask"].sum(dim=1).tolist()
        labels = full_inputs["input_ids"].clone()
        for idx, prefix_len in enumerate(prefix_lens):
            labels[idx, :prefix_len] = -100

        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        full_inputs["labels"] = labels
        return full_inputs
