# 실제 전장 무전 오디오 크로스 평가 및 도메인 스펙트럼 분석

> **분석 대상**: 한국어 전술 음성 QLoRA 모델 (`Qwen/Qwen3-ASR-1.7B-hf`, `configs/config_qwen3_korean.yaml`)  
> **관련 모듈**: [`src/analyze_domain_realism.py`](../src/analyze_domain_realism.py), [`src/eval_robustness.py`](../src/eval_robustness.py), [`src/preprocess.py`](../src/preprocess.py), [`src/build_field_dataset.py`](../src/build_field_dataset.py)

---

## 1. 개요 (Overview)

본 문서는 깨끗한 한국어 낭독체(`kresnik/zeroth_korean`)에 합성 전술 열화 파이프라인(`Bandpass 1400 Hz, Q=0.707`, `SNR -5 ~ 10 dB`)을 적용해 학습한 QLoRA 모델이 **실제 유튜브 군사 훈련·교신 영상에서 추출한 전장 무전 오디오(`Custom_WAV`, 17개 클립)** 환경으로 얼마나 전이되는지 검증한 결과를 정리합니다.

평가는 두 축으로 진행했습니다.
1. **물리적 스펙트럼 유사도 분석 (`analyze_domain_realism.py`)**: Clean, Synthetic Tactical, Real Battlefield 오디오 간 Welch PSD·Log-Mel 스펙트럼 분포 및 대역 통계 비교.
2. **실전 크로스 평가 (`eval_robustness.py --mode custom`)**: 동일 17개 실전 무전 클립에 대한 `Base`(Zero-shot) vs `LoRA`(Fine-tuned) 모델의 CER / Normalized CER 비교 및 오류 유형 질적 분석.

---

## 2. 도메인 물리적 유사도 분석 (`analyze_domain_realism.py`)

합성 전술 오디오(`Bandpass 1400 Hz, Q=0.707, SNR -5 ~ 10 dB`)가 실제 전장 무전 오디오(`data/field_manifest.csv`)의 음향 분포에 얼마나 근접했는지 정량 비교한 결과입니다.

### 2.1 정량 유사도 및 스펙트럼 지표 비교

| 비교 축 | Clean $\rightarrow$ Real | Synthetic $\rightarrow$ Real | 변화량 / 해석 |
| :--- | :---: | :---: | :--- |
| **Welch PSD Cosine Similarity** | `0.7205` | **`0.7801`** | **`+0.0596` 상승** |
| **Welch PSD JSD** (낮을수록 유사) | `0.1790` | **`0.1459`** | **`-0.0331` 감소** |
| **Mel-Spectrum Cosine Similarity** | `0.7626` | **`0.8247`** | **`+0.0622` 상승** |
| **Mel-Spectrum JSD** (낮을수록 유사) | `0.1556` | **`0.1298`** | **`-0.0258` 감소** |
| **Spectral Centroid** | - | Synthetic `3,167.4 Hz` vs Real `1,708.2 Hz` | 고주파 잡음 잔존 편차 존재 |

> [!NOTE]
> 재생목록 정제 후 로컬 17개 수동 검수 매니페스트(`checkpoints/domain_realism_report.json`) 재계산 시에도 Real Battlefield 오디오는 300–2,500 Hz 무전 대역 에너지 비율 `89.41%`, Spectral Centroid `1,562.9 Hz`를 기록했으며, Clean 대비 Synthetic의 Cosine Similarity 상승(`0.6030` $\rightarrow$ `0.7229`) 및 JSD 감소(`0.2304` $\rightarrow$ `0.1879`) 경향이 일관되게 재확인되었습니다.

### 2.2 스펙트럼 편차 고찰 (왜 Synthetic Centroid가 `3,167.4 Hz`로 높게 형성되었는가?)

1. **핵심 음성 대역(300–2,500 Hz) 모사 성공**:  
   Welch PSD와 Mel-Spectrum 모두에서 Synthetic $\rightarrow$ Real Cosine Similarity가 Clean $\rightarrow$ Real 대비 각각 `+0.0596`, `+0.0622` 상승하고 JSD가 감소했습니다. 이는 `TacticalAudioDegrader`의 대역통과 필터링이 실제 군용 무전기·인터콤의 협대역 음성 에너지 구조를 유효하게 모사했음을 의미합니다.
2. **백색잡음(AWGN) 후단 주입에 따른 3 kHz 이상 고주파 에너지 과다**:  
   `Spectral Centroid` 비교에서 합성 오디오(`3,167.4 Hz`)가 실제 전장 무전(`1,708.2 Hz`)보다 약 1.85배 높게 나타났습니다. 이는 현재 증강 파이프라인(`src/preprocess.py`)이 Bandpass 필터링 이후 전 대역에 걸쳐 평탄한 파워를 갖는 백색가우시안잡음(AWGN, `AddGaussianSNR`)을 더하기 때문입니다.
   - 실제 무전 채널은 안테나·코덱·리시버 특성상 **3 kHz 이상 고주파 영역이 급격히 감쇠(Roll-off)** 됩니다.
   - 반면 합성 오디오는 3–8 kHz 대역에도 균일한 백색잡음 플로어가 남아 있어, 고역 스펙트럼 특성과 실제 전장의 저역·중역 편중 소음 간 도메인 격차(Domain Gap)를 유발합니다.

---

## 3. 실제 전장 오디오(`Custom_WAV`, 17개 클립) 크로스 평가 결과 및 원인 분석

실제 전장 무전 오디오 17개 클립을 대상으로 `Base` 모델과 `LoRA` 파인튜닝 모델을 교차 평가한 결과입니다.

### 3.1 정량 평가 요약

| 모델 | CER (%) | Normalized CER (%) | 비고 |
| :--- | :---: | :---: | :--- |
| **Base (Zero-shot)** | `111.96%` | `133.05%` | 일부 극저 SNR 클립에서 250자 반복 환각 발생 |
| **LoRA (Fine-tuned)** | `146.41%` (`+34.45%p`) | `148.28%` (`+15.23%p`) | 표준 교신은 개선되었으나 `[2]`, `[5]` 반복 루프가 평균 왜곡 |

### 3.2 상세 원인 분석

#### 원인 1. 디코더 무한 반복 환각(Repetition Loop)에 의한 평균 CER 왜곡
- 전차 주포 사격음·엔진 굉음이 겹치거나 `Demucs` BGM 분리 후 위상 왜곡(**Musical Noise**)이 강하게 남은 극저 SNR 구간(`[2]`, `[5]`)에서, 자기회귀(Autoregressive) 디코더가 종료 토큰 생성에 실패하고 동일 토큰을 무한 반복 출력하는 현상이 발생했습니다.
  - **`Base` 모델**: `"아아아..."` 형태 약 250자 반복 출력
  - **`LoRA` 모델**: `"어때 그래..."` 형태 약 80회 반복 출력
- Levenshtein 편집 거리 기반 CER 계산 특성상, 전체 17개 샘플 중 1~2개 클립에서 수백 자의 삽입 오류(Insertion Error)가 발생하면 **개별 클립 CER이 500~1,000% 이상으로 폭증하며 전체 평균 CER이 100%를 초과**하게 됩니다.
- 또한 합성 훈련 데이터가 정상 상태(Stationary) AWGN 위주였기 때문에, 실제 전장의 비선형 충격음(포성)과 음원 분리 아티팩트가 결합된 분포 외(OOD) 음향 입력에서 LoRA 어댑터가 더 민감하게 반복 루프에 진입한 것으로 분석됩니다.

#### 원인 2. 화면 자막(OCR)과 에너지 분할 오디오 간의 시간 정렬 오차
- 유튜브 쇼츠 및 군 훈련 영상의 화면 자체 자막은 시청자 가독성을 위해 **여러 발화 문장이 한 프레임에 병합·지속 표기**되는 경우가 많습니다.
- 반면 오디오는 에너지/VAD 기준으로 3~9초 단위로 절단되므로, 짧은 오디오 클립 대비 정답 텍스트(`REF`)가 과도하게 길게 매핑되는 구간이 발생했습니다.
- 이 시간 정렬 불일치(Audio–Text Alignment Mismatch)는 모델이 오디오에 실제로 존재하는 음성을 정확히 전사하더라도 누락 어절에 대한 삭제 오류(Deletion Error)로 계산되어 `Base`와 `LoRA` 모두의 평균 CER을 높이는 구조적 요인이 되었습니다.

#### 정성적 긍정 성과 — 표준 야전 무전 교신 구간의 도메인 적응 효과
- 극한 포성 왜곡이나 급격한 시간 절단이 없는 **표준 야전 무전 교신 구간(`[1]`, `[9]`)** 에서는 파인튜닝된 `LoRA` 모델이 `Base` 모델보다 명확히 우수한 도메인 적응 성능을 보였습니다.
  - `"전차소대 출현"`, `"항상 행복합니다"` 등 군사 전술 어휘 및 한국어 띄어쓰기 복원 정확도가 `Base` 대비 향상됨을 확인했습니다.
- 이는 **협대역 + 저SNR 파인튜닝 자체가 전술 음성 인식에 유효한 방향**이며, 추론 안정화와 잡음 분포 현실화가 뒷받침될 경우 실전 성능 개선으로 직결될 수 있음을 입증합니다.

---

## 4. 향후 고도화 방안 (3단계 로드맵)

### Stage 1. 추론 안정화 (Inference Hardening — 즉시 적용)
1. **디코더 반복 페널티 적용 (`eval_robustness.py` / 추론 파이프라인)**
   - `model.generate(...)` 호출 시 `repetition_penalty`(예: `1.15 ~ 1.25`), `no_repeat_ngram_size`(예: `3 ~ 4`)를 적용하여 극저 SNR 및 잔여 잡음 구간에서의 `"아아아..."` / `"어때 그래..."` 무한 루프를 원천 차단합니다.
2. **추론 전 무음·비음성 게이팅 및 평가 지표 다각화**
   - 발화 에너지가 임계치 미만인 무음·순수 포성 구간을 추론 전에 필터링하고, 평균 CER 외에 **Median CER** 및 **Repetition Loop Rate**를 함께 리포트해 소수 이상치에 의한 지표 왜곡을 방지합니다.

### Stage 2. 현실적 전술 열화 합성 고도화 (Acoustic Simulation)
1. **필터·잡음 순서 재설계 및 유색 잡음 도입 (`src/preprocess.py`)**
   - 현재의 `Bandpass -> AWGN` 대신 `Speech + 유색 잡음(Pink/Engine/Impulse Noise) -> Bandpass(300~2,500 Hz)` 구조(또는 후단 Low-pass 감쇠)로 변경하여 3 kHz 이상 고주파 백색잡음을 억제하고 `Spectral Centroid`를 실제 무전 수준(`~1,700 Hz`)에 맞춥니다.
2. **실전 무전 채널 비선형 왜곡 반영**
   - 클리핑(Clipping), 협대역 보코더/코덱 압축 왜곡, 순간 충격파(포성·로터음) 등 비정상(Non-stationary) 잡음을 증강 파이프라인에 포함해 OOD 내성을 강화합니다.
3. **군사 도메인 발화·텍스트 보강**
   - 낭독체(`zeroth_korean`) 중심 학습에서 나아가 호출부호, 군사 전문 용어, 단문 명령조 발화 데이터(또는 합성 TTS 무전 데이터)를 소량 혼합합니다.

### Stage 3. 데이터 정제 및 강제 정렬 고도화 (Data & Alignment)
1. **발화 단위 Audio–Text 1:1 정렬 확립**
   - 화면 병합 자막을 그대로 사용하는 대신, 타임스탬프 기반 강제 정렬(Forced Alignment) 또는 수동 청취 검수를 통해 오디오 구간의 실제 발화와 `REF` 텍스트 길이를 정확히 일치시킵니다.
2. **Demucs 분리 아티팩트 제어**
   - BGM이 없는 순수 무전/인터콤 영상에 대해서는 `Demucs` 분리를 생략하여 위상 왜곡(Musical Noise) 유입을 막고, 배경음악이 있는 영상만 선택적으로 음원 분리를 적용하는 하이브리드 전처리로 전환합니다.
