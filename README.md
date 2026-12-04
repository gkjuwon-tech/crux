# `급소 (CRUX)` — 53.93M Single-Brain Strategic Planning Engine

**단일 두뇌(Single-Brain) 비-LLM 연속 잠재공간 전략 기획 엔진 (`CruxBrain`) 전체 소스코드 · 데이터 파이프라인 · 3D 지형 가이드 · Stage 1 Step 1,100 이어하기 키트**

> 📖 **시각화/구조 딥다이브 가이드**: [`docs/crux_3d_landscape_guide.md`](docs/crux_3d_landscape_guide.md) (512차원 에너지 지형 · `sparsemax` 급소/군살 수술 · 8명 낙하산 Rectified Flow · 4대 바이옴 레퍼런스 화보 포함)

---

## 1. 저장소 브랜치 구조 & 대용량 바이너리 위치 (즉시 이어하기)

무료 Colab Tesla T4 (`crux_t4_55m`, **53,927,753 params**)에서 3단계 커리큘럼 중 **Stage 1 (`1,100 / 25,000` steps)** 까지 학습된 상태에서 안전하게 일시정지되었습니다. 대용량 체크포인트와 Parquet 데이터셋은 `main` 브랜치를 가볍게(`~6.9 MiB`) 유지하기 위해 **전용 고아 브랜치(`orphan branches`) 두 곳에 45 MiB 청크 + SHA-256 무결성 해시와 함께 보관**되어 있어 별도 `gh release` 없이 순수 `git`만으로 바로 복원·재개할 수 있습니다.

| 브랜치 | 용도 & 포함된 파일 | 규모 / 상태 |
|---|---|---|
| `main` | 전체 모델/학습/데이터 파이프라인 소스코드, `colab_ops`, 3D 지형 가이드 + 이미지, `SHA256SUMS.txt`, `scripts/resume_from_github.sh` | **~6.9 MiB** (`--single-branch` 초고속 클론) |
| `ckpt-step1100` | `ckpt_latest.pt.part000..018` (`863,280,915` bytes), `ckpt_best.pt.part000..009` (`431,627,399` bytes), `SHA256SUMS.txt`, `metrics.jsonl`, `resolved_config.yaml`, `val_stage1_latest.md` | **Stage 1 Step 1,100** (`global_step=1099`), Best Val **Step 1,000** (`selection_score=2.19535`) |
| `dataset-final` | `crux_items_{train,val,test}.parquet.part*` + `crux_twins_{train,val,test}.parquet.part*` (6종 전수), `local_data.sha256`, `dataset_card.json`, `audit_report.md` | **단건 2,618,767건**(무덤 70.12%) + **쌍둥이 대결 쌍 387,717쌍** (~1.16 GiB) |
| `a100-bf16` | A100 BF16 학습 최적화 작업 브랜치 (`crux_a100_55m.yaml` 등) | 사용자 A100 에이전트 전용 브랜치 |

### Step 1,000 검증 지표 스냅샷 ([`runs/crux_t4_55m/val_stage1_latest.md`](runs/crux_t4_55m/val_stage1_latest.md))
- **Model Selection Score**: **2.1953** (Step 500 `2.1769` 대비 상승)
- **Graveyard ROC-AUC**: `0.5910` | PR-AUC: `0.8944` | False Positive (`>=55%`): `0.00%`
- **Twin Ranking Accuracy**: Energy `57.62%` | Composite `59.18%` | Hard Twins (`>=0.45` sim): `51.92%`
- **Composite MAE (`x100`)**: `25.28`

### 포함된 핵심 FP16 안정화 패치 (`crux_model/models/flow_generator.py`)
일시정지 전 Stage 1 `lr=3.50e-4` 워밍업 피크 구간(Step `993`, `1137`, `1142`, `1143`)에서 간헐적으로 발생하던 `RuntimeError: Non-finite FP16 loss` 원인을 Step 1,100 체크포인트 활성값 프로파일링으로 확정하고 **가중치 호환(`strict=True`) 패치**를 선반영해 두었습니다:
- **원인**: `CruxFlowGenerator.predict_velocity`의 `cond` 합산 텐서가 정규화되지 않은 채 `AdaLNFlowBlock`의 무제한 `shift, scale, gate`(`max ≈ 19.5`)로 들어가 `flow_gen.blocks.3` 활성값이 `13,693 -> >65,504` (FP16 상한 초과)로 폭증.
- **패치**:
  1. `CruxFlowGenerator.predict_velocity`: `cond = t_feat + b_feat + c_feat`를 파라미터 추가 없이 FP32 unit-RMS 정규화.
  2. `AdaLNFlowBlock.forward`: `shift, scale, gate`를 `2.0 * torch.tanh(raw / 2.0)`로 `(-2, +2)` 구간에 매끄럽게 제한.
- **검증**: Step 1,100 `ckpt_latest.pt` (`strict=True`, `53,927,753` params) 기준 `flow_gen.blocks.3` max가 **13,693 → 645.06**으로 21배 감소했고, `flow_loss=1.2585` (`nonfin=0`), `tests/test_full_suite.py` 100% 통과 확인 완료.

---

## 2. 저장소 폴더 구조

```text
crux/
├── README.md
├── .gitignore
├── scripts/
│   └── resume_from_github.sh       # 순수 git 1-커맨드 체크포인트/데이터 복원 + SHA256 검증 + 재개
├── docs/
│   ├── crux_3d_landscape_guide.md  # CRUX 3D 에너지 지형 & 물리 엔진 해설 도감 (598줄 + 프롬프트 체인)
│   └── images/                     # 생성된 3D 지형 프리뷰 3종
├── crux_model/                     # 핵심 단일 두뇌 신경망 + 3단계 학습/평가/추론 엔진
│   ├── configs/                    # tiny(7.2M), t4(53.9M, 130.6M), base(130.6M), large(395M), xl(913M)
│   ├── crux_model/
│   │   ├── models/                 # ByteSlotEncoder, EquilibriumBrain, EnergyWorldHead, FlowGenerator
│   │   ├── losses/                 # 이분산 NLL + Focal/Graveyard + Twin Rank + VICReg + Hype + Latent GRPO
│   │   ├── train/                  # 3-Stage Trainer (FP16/BF16, EMA, checkpoint resume)
│   │   ├── eval/                   # 7대 지표 평가 리포트 생성기
│   │   ├── inference/              # CruxPlanner + CruxPrescription JSON + PrecedentIndex
│   │   └── translator/             # AntiEgoTranslator (출력 전용 JSON->한국어 통역 + 충실도 가드)
│   ├── scripts/                    # colab_train_driver.py, launch_*.sh, build_retrieval_index.py, run_demo_inference.py
│   └── tests/test_full_suite.py    # 아키텍처·그래디언트·E2E 3단계 검증 스위트
├── crux_data/                      # 비-LLM 100% 실데이터 정제/대조쌍 구축 파이프라인 (00~11 스크립트 + DataLoader)
├── colab_ops/                      # 무료 Colab T4 자율 감시/청크 업로드/원격 벤치 스크립트 모음
└── runs/crux_t4_55m/               # Step 1,100까지의 config, metrics.jsonl, val 리포트, SHA256SUMS.txt
```

---

## 3. 바로 이어서 학습 재개하기 (Quick Resume)

### A. 체크포인트 + 데이터셋 한 번에 복원하고 Step 1,100부터 이어달리기
```bash
git clone --single-branch --branch main https://github.com/gkjuwon-tech/crux.git
cd crux

# GPU 환경 패키지 설치 (CUDA 12+ 기준)
pip install -r crux_model/requirements_gpu.txt

# origin/ckpt-step1100 & origin/dataset-final에서 체크포인트 + 6개 Parquet(~1.16 GiB) 복원 후
# SHA-256 검증까지 마치고 Step 1,100부터 바로 재개!
bash scripts/resume_from_github.sh --run
```
> *참고*: A100 / L4 / 4090 같은 Ampere+ GPU라면 `bash scripts/resume_from_github.sh --run --bf16` (또는 `a100-bf16` 브랜치 config 사용)으로 돌리면 FP16 오버플로 걱정 없이 훨씬 빠르고 안정적입니다. (체크포인트는 FP16으로 저장되었으므로 BF16 재개 시 `GradScaler` 상태는 무시하거나 초기화해도 모델·옵티마이저·EMA는 그대로 이어집니다.)

### B. 다른 브랜치(`a100-bf16` 등)에서 체크포인트와 Parquet만 수동으로 내려받기
```bash
# 1) 체크포인트 복원 (Stage 1 Step 1,100)
mkdir -p runs/crux_t4_55m _tmp_ckpt
git fetch --depth=1 origin ckpt-step1100
git archive FETCH_HEAD | tar -x -C _tmp_ckpt
cat _tmp_ckpt/ckpt_latest.pt.part* > runs/crux_t4_55m/ckpt_latest.pt
cat _tmp_ckpt/ckpt_best.pt.part*   > runs/crux_t4_55m/ckpt_best.pt
cp _tmp_ckpt/{SHA256SUMS.txt,metrics.jsonl,resolved_config.yaml,val_stage1_latest.md} runs/crux_t4_55m/
rm -rf _tmp_ckpt
(cd runs/crux_t4_55m && sha256sum -c SHA256SUMS.txt)

# 2) 6개 최종 Parquet 데이터셋 복원 (~1.16 GiB)
mkdir -p crux_data/final _tmp_data
git fetch --depth=1 origin dataset-final
git archive FETCH_HEAD | tar -x -C _tmp_data
for f in crux_items_train.parquet crux_items_val.parquet crux_items_test.parquet \
         crux_twins_train.parquet crux_twins_val.parquet crux_twins_test.parquet; do
  cat "_tmp_data/${f}".part* > "crux_data/final/${f}"
done
cp _tmp_data/{local_data.sha256,dataset_card.json,audit_report.md} crux_data/final/
rm -rf _tmp_data
(cd crux_data/final && sha256sum -c local_data.sha256)
```

### C. 코드 무결성 & CPU 통합 테스트 실행
```bash
PYTHONPATH="$PWD/crux_model" python3 crux_model/tests/test_full_suite.py
```

---

## 4. 3단계 학습 커리큘럼 (`crux_t4_55m.yaml`)
1. **Stage 1 (`25,000` steps — 현재 `1,100`까지 완료)**: Joint Item + Twin + JEPA/VICReg + Hype-Invariance + Rectified Flow Matching
2. **Stage 2 (`8,000` steps)**: Hard-Twin (`surface_similarity >= 0.35`) 집중 변별 + 고강도 과대광고 백신(`hype_aug_prob=1.0`) + 무덤 오탐 페널티
3. **Stage 3 (`3,000` steps)**: Stage 2 오라클/기준 Flow 동결 후 `CruxFlowGenerator` Advantage-Weighted Latent GRPO 미세조정
4. **완료 후 자동 실행 (`--build-index`)**: `PrecedentIndex` 검색 인덱스 구축 및 `test_report.{md,json}` 출력
