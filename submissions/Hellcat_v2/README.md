# Hellcat v2: 한국어 전술 무전 인식 (Whisper large-v3-turbo 미세조정)

Team Hellcat (1조). 한국어로 바뀐 이 챌린지(Qwen3-ASR, `zeroth_korean`, Custom_WAV)에 다시 제출합니다. 이전 `submissions/Hellcat/`은 영어(LibriSpeech) 판 제출입니다.

## 결과 (`zeroth_korean` test[:200], 이 저장소의 평가 코드 그대로)

CER은 %이고 낮을수록 좋습니다. 6조 수치는 `index.html` 표 3에서 가져왔습니다.

| 모델 | Clean | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---|---|---|---|---|
| Qwen3-ASR-1.7B Base (zero-shot) | 7.62 | 10.06 | 13.32 | 22.53 | 50.18 |
| Clean-only LoRA | 3.60 | 7.17 | 10.08 | 21.14 | 55.99 |
| **Hellcat v2** (잡음 `mixed` + `post_filter`, `config_qwen3_korean.yaml`과 같음) | **2.31** | **3.82** | **6.67** | **13.52** | **31.02** |
| **Hellcat v2** (잡음 `white`, 후단 필터 없음) | **2.31** | **4.55** | **7.94** | **16.09** | **32.54** |

- **표 3과 잡음 설정 비교:** 표 3이 어느 잡음 설정으로 쟀는지 페이지에 나와 있지 않습니다. 그래서 두 설정을 모두 쟀습니다.
- **두 설정 모두 앞섬:** 다섯 조건 모두에서 Base와 Clean-only LoRA보다 낮습니다. −5 dB에서는 Base 대비 약 19%p 낮습니다.
- **조건별 자료:** WER, NormCER, 문장별 전사는 `snr_mixed_postfilter.json`, `snr_white.json`에 있습니다.

**Custom_WAV 데모 클립 1개:** `assets/audio/field_clip_01.wav`(정답은 `index.html`에 있는 clip_001 문장)를 같은 디코딩으로 쟀습니다. CER은 56.82%입니다.
- 예측: "미더들이 비키에 경비자에게 항상 행복합니다 강원팀 파이팅"
- 정답: "통제 01 공격준비 끝 그대들이 있기에 중대장이 항상 행복합니다 강호중대 파이팅"
- 나머지 16개 클립은 공개되어 있지 않습니다. **Custom_WAV 전체 평가를 부탁드립니다**(아래 명령).

## 평가 방법

`eval_hellcat.py`는 점수를 정하는 부분에 이 저장소의 함수를 고치지 않고 그대로 씁니다.
- `src.eval_robustness._apply_fixed_snr_degradation`: Bandpass 1400 Hz, Q 0.707, 고정 SNR, 시드 42 + 조건 순서
- `src.eval_metrics.load_model_for_eval`, `run_evaluation`: `repetition_penalty` 1.2, `no_repeat_ngram_size` 3, 오디오 1초당 토큰 8개 상한
- `compute_wer_cer`, `normalize_for_cer`

다른 점은 데이터를 읽는 방법 하나입니다. test[:200]만 쓰도록 test parquet을 직접 읽어서, 2만 2천 발화짜리 train split을 받지 않게 했습니다. 모델은 LoRA가 아닌 전체 가중치라서 `--model_id`(모델 폴더)로 넘기고 `--checkpoint_dir`은 쓰지 않습니다.

```bash
pip install -r requirements.txt
python submissions/Hellcat_v2/download_weights.py weights/hellcat-whisper-turbo-ko-tactical   # 3.2 GB, sha256 확인
# Custom_WAV (운영자 보유 data/field_manifest.csv + data/field_audio/)
python submissions/Hellcat_v2/eval_hellcat.py custom --model_dir weights/hellcat-whisper-turbo-ko-tactical \
    --manifest data/field_manifest.csv --out submissions/Hellcat_v2/custom_wav.json
# 같은 일을 기존 스크립트로 하려면(Baseline 자리에 우리 모델이 들어갑니다)
python src/eval_robustness.py --mode custom --custom_manifest data/field_manifest.csv \
    --model_id weights/hellcat-whisper-turbo-ko-tactical --model_family whisper --language Korean
# SNR 곡선 재현
python submissions/Hellcat_v2/eval_hellcat.py snr --model_dir weights/hellcat-whisper-turbo-ko-tactical \
    --noise_type mixed --post_filter --out submissions/Hellcat_v2/snr_mixed_postfilter.json
```

측정 환경은 RTX 5090, torch 2.14.1, transformers 5.27.0입니다.

## 모델

- **기반 모델:** `openai/whisper-large-v3-turbo` (MIT)
- **미세조정 방식:** 전체 파라미터를 2 epoch 학습했습니다. lr 1e-5, 유효 배치 32, bf16 autocast입니다. 학습 스크립트는 8조 CampusVoice-RT의 `scripts/whisper_sft.py`이고, 가중치만 float32로 읽게 바꿨습니다.
- **학습 데이터:** 8조 CampusVoice-RT의 참가자 학습셋입니다(12,597발화, 34.1시간).
  - 음성: Zeroth Korean **train** 샤드 0–2와 FLEURS ko_kr train
  - 잡음: FSD50K 잡음을 SNR −3~20 dB로 섞었고, 15%는 깨끗한 음성입니다.
- **쓰지 않은 데이터:** Zeroth Korean test(이 평가셋)와 Custom_WAV는 학습과 모델 선택 어디에도 쓰지 않았습니다.
- **무전 대역 증강 없음:** 학습에 Bandpass나 무전 대역 증강은 넣지 않았습니다. 그래서 이 결과는 이 챌린지의 열화에 맞춰 조정한 것이 아닙니다.
- **가중치:** https://github.com/p030610/Speech-Challenge-2026/releases/tag/hellcat-whisper-turbo-ko-tactical-v1 (파일별 sha256은 `SHA256SUMS`)

## 출처와 라이선스

- **모델:** Whisper(MIT)
- **음성 데이터:** Zeroth Korean(CC BY 4.0), FLEURS(CC BY 4.0)
- **잡음 데이터:** FSD50K 클립(CC0·CC BY)
