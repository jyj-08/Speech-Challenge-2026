# Speech Challenge 2026

전장 및 극한 소음 환경에서의 음성 인식(STT, Speech-to-Text)을 위한 연구/MLOps 표준 기반 Whisper 모델 파인튜닝 프로젝트입니다. 구형 무전기 대역폭 제한(Narrowband) 및 가우시안 노이즈(-5dB ~ 0dB SNR)가 결합된 열화 환경에서 LoRA(PEFT)를 적용해 음성 인식 성능(WER/CER)을 개선합니다.

---

## 📁 프로젝트 구조 (Repository Structure)

```text
Speech-Challenge-2026/
├── configs/                    # 실험 및 하이퍼파라미터 설정 파일
│   ├── default_config.yaml     # 모델, 데이터셋, LoRA, 훈련 하이퍼파라미터 기본 설정
│   ├── config_rank32.yaml      # [Ablation] LoRA 랭크 확장(r=32) 실험 설정
│   └── config_all_attn.yaml    # [Ablation] 전체 어텐션(q, k, v, out) 확장 실험 설정
│
├── data/                       # 로컬 데이터셋 저장소 (.gitignore 대상)
│
├── checkpoints/                # 모델 가중치 및 학습 체크포인트 (.gitignore 대상)
│
├── docs/                       # 기술 분석 및 실험 리포트
│   └── field_evaluation_analysis.md # 실제 전장 무전 크로스 평가 & 도메인 스펙트럼 분석
│
├── notebooks/                  # 탐색 및 코랩 실행용 노트북
│   ├── exploration.ipynb       # EDA, 오디오 재생/시각화, 샘플 추론 비교
│   └── run_on_colab.ipynb      # 구글 코랩(Colab) 원클릭 학습/평가 실행 템플릿
│
├── src/                        # 핵심 머신러닝 모듈
│   ├── __init__.py
│   ├── data_loader.py          # LibriSpeech 등 오디오 데이터셋 다운로드 및 로드
│   ├── preprocess.py           # 무전 대역폭/노이즈 열화 증강, Whisper 특징 추출 & DataCollator
│   ├── model.py                # Whisper 모델 로드 및 LoRA(PEFT) 설정
│   ├── train.py                # 엔드투엔드 학습/평가 파이프라인 및 Config 연동 메인 진입점
│   ├── eval_metrics.py         # 독립 평가 스크립트 (WER, CER, Normalized CER 산출)
│   ├── eval_robustness.py      # SNR 단계별 곡선 및 커스텀 전장 오디오 강건성 교차 평가
│   ├── build_field_dataset.py  # 유튜브(영상/쇼츠/재생목록) 추출, Demucs BGM 제거, VAD 분할, 화면 OCR & 무전 필터링
│   ├── analyze_domain_realism.py # Clean vs 합성 노이즈 vs 실제 전장 PSD/Mel 유사도 정량 분석 & 시각화
│   └── utils.py                # 재현성을 위한 시드 고정, 로깅 설정, YAML 파서
│
├── tests/                      # 단위 테스트 (Unit Tests)
│   ├── __init__.py
│   ├── test_preprocess.py      # 전처리 및 열화 텐서 차원 정합성 검증 테스트
│   ├── test_qwen3_dtype.py     # Qwen3-ASR PEFT 혼합 정밀도(dtype) 정합성 테스트
│   └── test_domain_realism.py  # 전장 매니페스트 빌더(OCR/무전 필터) 및 도메인 유사도 분석 테스트
│
├── requirements.txt            # 프로젝트 의존성 패키지 목록
├── .gitignore                  # 대용량 데이터, 모델 체크포인트, 캐시 파일 제외
└── README.md                   # 프로젝트 개요 및 실행 가이드
```

---

## 🛠 설치 방법 (Installation)

가상환경(venv 또는 conda)을 활성화한 후 아래 명령어로 필요한 패키지를 설치합니다:

```bash
pip install -r requirements.txt
```

---

## 🚀 실행 가이드 (Usage)

### 1. 설정(Config) 기반 모델 학습 (`train.py`)
`configs/default_config.yaml`에 정의된 하이퍼파라미터를 바탕으로 전체 파이프라인(데이터 로드 ➔ 열화 증강 ➔ Zero-shot 평가 ➔ LoRA 파인튜닝 ➔ 재평가)이 자동으로 실행됩니다.

```bash
# 기본 config(configs/default_config.yaml)를 적용하여 실행
python src/train.py

# 특정 config 파일을 지정하여 실행
python src/train.py --config configs/default_config.yaml

# Ablation Study: LoRA Rank 32 실험 실행
python src/train.py --config configs/config_rank32.yaml

# Ablation Study: 전체 어텐션 모듈(q, k, v, out) 확장 실험 실행
python src/train.py --config configs/config_all_attn.yaml

# CLI 인자를 전달하여 특정 하이퍼파라미터 오버라이드
python src/train.py --epochs 3 --batch_size 4 --learning_rate 0.0005 --output_dir checkpoints/exp_01
```

### 2. 학습 완료 모델 평가 (`eval_metrics.py`)
학습된 LoRA 체크포인트 또는 사전학습 모델에 대해 테스트 데이터셋에서 WER 및 CER 지표를 독립적으로 평가하고 결과를 저장할 수 있습니다.

```bash
# 기본 사전학습 모델의 전장 열화 환경 평가
python src/eval_metrics.py --model_id openai/whisper-small

# 학습된 LoRA 체크포인트 평가 및 결과 JSON 저장
python src/eval_metrics.py \
    --checkpoint_dir checkpoints/tactical_whisper \
    --metrics wer cer \
    --output_file checkpoints/eval_results.json
```

### 3. 단위 테스트 실행 (`pytest`)
작성된 오디오 전처리 및 텐서 연산 로직이 차원 에러나 비정상 수치(NaN, Inf) 없이 안전하게 동작하는지 검증합니다:

```bash
pytest tests/ -v
```

### 4. 인터랙티브 탐색 및 EDA (`notebooks/exploration.ipynb`)
주피터 랩 또는 VS Code에서 `notebooks/exploration.ipynb`를 열어 아래 작업들을 인터랙티브하게 확인하실 수 있습니다:
* 원본 Clean 오디오 청취 및 파형 시각화
* 구형 무전기 필터링 및 노이즈 합성 오디오 비교 (Waveform & Spectrogram)
* Whisper Zero-shot 예측 vs 정답 레이블 텍스트 비교
* LoRA 학습 파라미터 구조 확인

### 5. 구글 코랩(Colab) 원클릭 실행 (`notebooks/run_on_colab.ipynb`)
Google Colab 환경에서 GPU 가속기를 활용하여 손쉽게 학습 파이프라인을 구동할 수 있습니다 (Hugging Face datasets 자동 캐싱 적용으로 수동 데이터 복사 과정 생략):
1. Google Drive 마운트 및 저장소 동기화 (`git clone` / `git pull origin main`)
2. 의존성 패키지 일괄 설치 (`pip install -r requirements.txt`)
3. 1-Step 스모크 테스트 (`configs/config_qwen3_korean.yaml`)
4. 한국어 4-bit QLoRA 본 학습 실행 및 Google Drive 영구 저장
5. SNR 단계별 강건성 교차 평가 (`Clean -> 10dB -> 5dB -> 0dB -> -5dB`) 및 커스텀 전장 오디오 평가

### 6. 실제 전장 테스트셋 구축 및 도메인 유사도 검증 (`build_field_dataset.py`, `analyze_domain_realism.py`)
```bash
# 1) data/urls.txt(일반 영상/쇼츠/재생목록 URL)에서 BGM 제거 + 에너지 분할 + 화면 OCR + 무전 대역 필터링
python src/build_field_dataset.py \
    --urls_file data/urls.txt \
    --auto_segment \
    --remove_bgm \
    --ocr_subtitles \
    --filter_radio_only

# 2) 기존 field_manifest.csv에서 스튜디오·기자 멘트 제외(--filter_radio_only) 및 화면 하단 자막 OCR 보완
python src/build_field_dataset.py \
    --enrich_manifest data/field_manifest.csv \
    --urls_file data/urls.txt \
    --filter_radio_only \
    --ocr_subtitles

# 3) Clean vs 합성 전장 노이즈 vs 실제 전장 오디오 간 PSD / Mel 스펙트럼 유사도 정량 분석
python src/analyze_domain_realism.py \
    --field_manifest data/field_manifest.csv \
    --report_path checkpoints/domain_realism_report.json \
    --plot_path checkpoints/domain_realism_comparison.png

# 4) 실제 전장 테스트셋 기준 Baseline vs QLoRA 모델 성능 비교
python src/eval_robustness.py \
    --config configs/config_qwen3_korean.yaml \
    --mode custom \
    --custom_manifest data/field_manifest.csv \
    --checkpoint_dir checkpoints/tactical_qwen3_korean
```

---

## 📊 실전 전장 오디오 평가 및 도메인 분석 요약

합성 전술 오디오(`Bandpass 1400Hz Q=0.707, SNR -5~10dB`)로 파인튜닝한 한국어 QLoRA 모델(`Qwen/Qwen3-ASR-1.7B-hf`)과 실제 전장 무전 오디오(`Custom_WAV`, 17개 클립) 간 크로스 평가 및 스펙트럼 비교 요약입니다. 자세한 분석과 고도화 로드맵은 [docs/field_evaluation_analysis.md](docs/field_evaluation_analysis.md)에서 확인할 수 있습니다.

* **도메인 물리적 유사도 (`analyze_domain_realism.py`)**:
  * **Welch PSD Cosine Similarity**: Clean `0.7205` $\rightarrow$ Synthetic `0.7801` (`+0.0596`), JSD `0.1790` $\rightarrow$ `0.1459` 감소
  * **Mel-Spectrum Cosine Similarity**: Clean `0.7626` $\rightarrow$ Synthetic `0.8247` (`+0.0622`), JSD `0.1556` $\rightarrow$ `0.1298` 감소
  * 300–2,500 Hz 핵심 음성 대역 구조는 유사하게 모사했으나, AWGN 합성 특성상 3 kHz 이상 고주파 에너지가 실제보다 높게 형성됨 (`Spectral Centroid`: Synthetic `3,167.4 Hz` vs Real `1,708.2 Hz`).
* **실전 크로스 평가 (`Custom_WAV`, 17개 클립)**:
  * **정량 결과**: `Base CER 111.96%` vs `LoRA CER 146.41%` (`+34.45%p`), `Base NormCER 133.05%` vs `LoRA NormCER 148.28%`
  * **핵심 원인**: 극저 SNR·포성·Demucs 위상 왜곡 구간(`[2]`, `[5]`)에서의 디코더 무한 반복 환각(Repetition Loop)으로 인한 삽입 오류 급증, 및 화면 자막과 분할 오디오 간 시간 정렬 오차.
  * **도메인 적응 성과**: 표준 야전 무전 교신 구간(`[1]`, `[9]`)에서는 `LoRA` 모델이 `Base` 대비 군사 어휘 및 띄어쓰기(`"전차소대 출현"`, `"항상 행복합니다"`)를 더 정확하게 복원함.
* **향후 개선**: (1) 추론 시 `repetition_penalty`/`no_repeat_ngram_size` 적용, (2) 유색 잡음 + 후단 Bandpass/Low-pass 기반 현실적 열화 합성, (3) 발화 단위 Audio–Text 강제 정렬 및 Demucs 선택 적용.
