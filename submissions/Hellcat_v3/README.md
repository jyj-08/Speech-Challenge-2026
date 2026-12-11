# Hellcat v3: 한국어 전술 무전 인식 (무전 채널 증강 추가)

Team Hellcat (1조). v2(`submissions/Hellcat_v2/`)에서 이어서 학습한 Track 1 제출입니다. v2 결과에 남겨 주신 지적대로 **무전 대역 제한(Bandpass) 증강을 넣었습니다**.

## 결과 (Track 1 기준, 이 저장소의 평가 코드 그대로)

### 합성 0 dB (`zeroth_korean` test[:200])

| 모델 | 백색잡음 0 dB CER | 백색잡음 0 dB WER | mixed + post_filter 0 dB CER |
|---|---|---|---|
| Stage 1 LoRA (Track 1 1위) | 14.93 | 31.34 | — |
| Hellcat v2 | 16.09 | 34.83 | 13.52 |
| **Hellcat v3** | **12.51** | **27.50** | **11.10** |

다섯 조건 전체(CER %):

| 모델 | Clean | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---|---|---|---|---|
| Hellcat v3, 백색잡음 | 1.73 | 4.06 | 6.20 | 12.51 | 27.07 |
| Hellcat v3, mixed + post_filter | 1.73 | 2.95 | 4.97 | 11.10 | 26.08 |
| Hellcat v2, 백색잡음 | 2.31 | 4.55 | 7.94 | 16.09 | 32.54 |

WER, NormCER, 문장별 전사는 `snr_white.json`, `snr_mixed_postfilter.json`에 있습니다.

### Custom_WAV

공개된 클립 1개(`assets/audio/field_clip_01.wav`, 정답은 `index.html`의 clip_001 문장)만 잴 수 있었습니다. 결과는 `field_clip_01.json`에 있습니다.

| 모델 | CER | WER |
|---|---|---|
| Hellcat v2 | 56.82 | — |
| **Hellcat v3** | **52.27** | **81.82** |

- 예측: "독교에 대응하라 고객님께 기사들이 믿기에 준비가행을 항상 행복합니다 강호진제 화이팅"
- 정답: "통제 01 공격준비 끝 그대들이 있기에 중대장이 항상 행복합니다 강호중대 파이팅"
- 클립 1개라 17개 전체 결과는 알 수 없습니다. **Custom_WAV 전체 평가를 부탁드립니다**(아래 명령).

## 평가 방법

`eval_hellcat.py`는 v2와 같습니다. 점수를 정하는 부분은 이 저장소의 함수를 고치지 않고 그대로 씁니다.
- `src.eval_robustness._apply_fixed_snr_degradation`
- `src.eval_metrics.load_model_for_eval`, `run_evaluation`(환각 억제 디코딩 포함)
- `compute_wer_cer`

```bash
pip install -r requirements.txt
python submissions/Hellcat_v3/download_weights.py weights/hellcat-whisper-turbo-ko-tactical-v3   # 3.2 GB, sha256 확인
# Custom_WAV (운영자 보유 data/field_manifest.csv)
python submissions/Hellcat_v3/eval_hellcat.py custom --model_dir weights/hellcat-whisper-turbo-ko-tactical-v3 \
    --manifest data/field_manifest.csv --out submissions/Hellcat_v3/custom_wav.json
# 합성 0 dB 재현 (백색잡음)
python submissions/Hellcat_v3/eval_hellcat.py snr --model_dir weights/hellcat-whisper-turbo-ko-tactical-v3 \
    --noise_type white --out submissions/Hellcat_v3/snr_white.json
```

측정 환경은 RTX 5090, torch 2.14.1, transformers 5.27.0입니다.

## 모델

- **시작점:** Hellcat v2 가중치(`openai/whisper-large-v3-turbo` 전체 미세조정)
- **학습 방식:** 전체 파라미터를 1 epoch 더 학습했습니다(687 스텝). lr 5e-6, 유효 배치 32, bf16 autocast입니다. 학습 스크립트는 `train_radio.py`입니다.
- **학습 데이터:** Zeroth Korean **train** 전체에서 마지막 300발화를 뺀 나머지입니다. 뺀 300발화는 모델 확인용으로만 썼습니다.
- **무전 채널 증강(학습 중 매번 무작위):**
  - 10%는 깨끗한 음성
  - 70%는 무전 대역 제한: Butterworth 대역 통과(하한 200~450 Hz, 상한 2,200~3,800 Hz, 차수 2~6)
  - 잡음: SNR −6~20 dB(절반은 5 dB 아래). 백색 45%, 분홍 20%, FSD50K 실외 잡음 35%
  - 대역 제한한 경우에는 잡음을 섞은 뒤 대역 필터를 한 번 더(50%), 8 kHz 왕복(40%), 8비트 μ-law(30%), 포화(30%)
- **쓰지 않은 데이터:**
  - Zeroth Korean test(합성 평가셋)는 학습과 모델 선택 어디에도 쓰지 않았습니다.
  - Custom_WAV와 그 출처(`data/urls.txt`의 재생목록)도 쓰지 않았습니다.
  - `field_clip_01`은 결과를 적는 데만 썼고, 모델 선택에는 쓰지 않았습니다. 학습은 한 번만 돌렸습니다.
- **가중치:** https://github.com/p030610/Speech-Challenge-2026/releases/tag/hellcat-whisper-turbo-ko-tactical-v3 (파일별 sha256은 `SHA256SUMS`)

## 출처와 라이선스

- **모델:** Whisper(MIT)
- **음성 데이터:** Zeroth Korean(CC BY 4.0). v2 단계에서 FLEURS(CC BY 4.0)도 썼습니다.
- **잡음 데이터:** FSD50K 클립(CC0·CC BY). 8조 CampusVoice-RT의 학습용 잡음 묶음(600개)입니다.
