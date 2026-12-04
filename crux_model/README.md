# `급소 (CRUX)` — Single-Brain Non-LLM Strategic Planning Engine

**단일 두뇌(Single-Brain) 비-LLM 전략 기획 AI 아키텍처 & 풀스택 GPU 학습/평가/추론 코드베이스**

`CRUX`는 입력 인코딩·판 읽기·병목 탐색·세계 모델 예측·잠재공간 피벗 개입 생성까지 **단 한 번도 LLM을 호출하지 않고**, 오직 **2,618,767건 단건(70.12% 무덤/실패 포함) + 387,717쌍 쌍둥이 대조 데이터(`/home/antigravity/crux_data/final/`)** 위에서 연속 잠재공간 전체를 종단간 학습한다.

LLM은 오직 **최종 처방전 JSON을 읽고 사람 말로 1:1 번역하는 출력 전용 통역사(`AntiEgoTranslator`, `KRAFTON/Raon-1-mini` / `Qwen/Qwen3.8-27B`)** 역할만 수행한다.

---

## 1. 단일 두뇌 아키텍처 구조 (`CruxBrain`)

1. **`DynamicByteSlotEncoder` (`crux_model/models/byte_slot_encoder.py`)**
   - BPE/토크나이저 없이 순수 UTF-8 바이트 스트림(`0..255 + PAD/BOS/EOS`)을 다중 스케일 인과 컨볼루션 + RoPE Causal Transformer로 읽는다.
   - 자체 학습한 **Next-Byte 정보 놀람도(Surprise)** 가중치를 부여한 Perceiver Cross-Attention으로 긴 텍스트를 고정 개수 `M`개의 **지형/제약 슬롯**으로 동적 압축한다.
   - 3채널 Blake2b 구조 해시벡터(`기존 공통/제거/추가`)는 학습 중 35% 확률로 드롭(Modality Dropout)되어 **실전 추론 시 순수 텍스트만으로도 100% 작동**한다.

2. **`DynamicEquilibriumBrain` (`crux_model/models/equilibrium_core.py`)**
   - 분야 하드코딩 ZERO. 입력된 판(Board) 벡터 `z_board_ctx`를 읽은 **Dynamic Hyper-Controller**가 매 입력마다 각 레이어의 `FiLM(gamma, beta)`, 저랭크 동적 어텐션 가중치 `(A, B)`, 그리고 슬롯 간 동적 관계 엣지 바이어스 `E_rel`을 실시간 생성한다.
   - `[기존 판 슬롯 M, 제안서 슬롯 M, CRUX, SUB, ADD, ENERGY]` 통합 상태를 `T`회(`eq_steps_train` -> 추론 시 `eq_steps_eval`로 확장) 반복 수렴(Equilibrium Settling)시키며 학습된 Ponder Gate로 가중 통합한다.

3. **`CruxEnergyWorldHead` (`crux_model/models/energy_world_head.py`)**
   - `sparsemax`를 통해 기존 판의 **핵심 병목(Bottleneck)** 과 제안서의 **유효 급소(Crux) vs 군살(Bloat)** 슬롯을 희소 추출하고, 바이트-슬롯 라우팅 행렬로 역투영해 UTF-8 원문 문자열 스팬으로 정확히 짚어낸다.
   - **정확한 타겟 치역 보존**:
     - `survival`: `sigmoid` (`0 ~ 100%`)
     - `disruption`: `tanh` (**`-100 ~ +100`**, OpenAlex CD-index 원시 부호 보존!)
     - `efficiency`: `sigmoid` (`0 ~ 100%`)
     - `composite`: `sigmoid` (`0 ~ 100%`)
   - 재사용 가능한 `evaluate_intervention(z_board, delta)`로 각 축별 불확실성(`std`)·예측 복잡도·무덤 확률·계획 에너지 `E(z, δ)`를 즉시 산출한다.

4. **`CruxFlowGenerator` (`crux_model/models/flow_generator.py`)**
   - 로보틱스 제어 계열 **Conditional Rectified Flow Matching + Classifier-Free Guidance(CFG)** 로 목표 판에서 높은 생존·파괴력·군살제거 효율을 내는 수술용 개입 잠재벡터 `delta`를 연속 생성한다.
   - 추론 시 `WorldHead` 에너지 기울기 + 복잡도 페널티 + **GFlowNet 코사인 다양성 반발력**으로 정제해 상호 중복되지 않는 `K`개의 급소 피벗을 발견한다.

---

## 2. 3단계 학습 커리큘럼 (`CruxTrainer`)

1. **Stage 1 (Joint Pretrain)**: 단건 4축 이분산 NLL 회귀 + 무덤 비대칭 Focal/오탐 페널티 + Twin 공개 처형 Bradley-Terry 랭킹 + VICReg 붕괴 방지 + Byte-Surprise LM + Rectified Flow Matching.
2. **Stage 2 (Hard-Twin + Hype Vaccination)**: 표면 유사도가 높은 하드 쌍둥이(`surface_similarity >= 0.35`) 집중 가중 + 미사여구/과장 홍보문구 주입 시 에너지/점수 상승을 억제하는 비대칭 과대광고 면역 학습.
3. **Stage 3 (Latent-Space GRPO)**: Stage 2에서 보정된 Encoder/Core/World Oracle 및 기준 Flow를 동결하고, Flow Generator만 그룹 상대 보상(`Survival + Disruption + Efficiency - Bloat - Uncertainty + SiblingDiversity`) 기반 **Advantage-Weighted Latent GRPO + Velocity KL Anchor**로 정밀 튜닝한다.

---

## 3. 모델 규모별 YAML 프리셋 & GPU 권장 사양

| 프리셋 | `d_model` / `n_slots` / `layers` | 용도 및 권장 GPU |
|---|---|---|
| `configs/crux_tiny_debug.yaml` | `192 / 16 / 2` (**7.21M**) | CPU 통합 테스트 & 3단계 파이프라인 즉시 검증 |
| `configs/crux_base_120m.yaml` | `768 / 32 / 4` (**130.56M**) | **단일 GPU 24GB** (`RTX 4090 / A10G / L4`, BF16) |
| `configs/crux_large_450m.yaml` | `1152 / 48 / 7` (**395.40M**) | **1× A100/H100 80GB** 또는 **4× 4090 DDP** (Grad Ckpt ON) |
| `configs/crux_xl_1b.yaml` | `1536 / 64 / 9` (**912.93M**) | **4×–8× H100 80GB Multi-GPU DDP/FSDP** |

---

## 4. 바로 실행 가능한 명령어

### A. 현재 VM에서 전체 테스트 + 미니 E2E 학습/평가/추론 검증 (CPU)
```bash
bash /home/antigravity/crux_model/scripts/run_smoke_cpu.sh
```

### B. GPU 환경 패키지 설치 & 단일 GPU 학습 시작 (`crux_base_120m`)
```bash
pip install -r /home/antigravity/crux_model/requirements_gpu.txt
cd /home/antigravity/crux_model
bash scripts/launch_single_gpu.sh configs/crux_base_120m.yaml /home/antigravity/crux_runs/base_120m all auto
```

### C. 멀티 GPU 분산 학습 시작 (`torchrun` DDP / FSDP)
```bash
cd /home/antigravity/crux_model
NUM_GPUS=4 bash scripts/launch_multi_gpu_ddp.sh configs/crux_large_450m.yaml /home/antigravity/crux_runs/large_450m all auto
# 또는 1B FSDP:
NUM_GPUS=8 bash scripts/launch_multi_gpu_ddp.sh configs/crux_xl_1b.yaml /home/antigravity/crux_runs/xl_1b all auto
```

### D. 단독 평가 & KRAFTON/Raon-1-mini 통역사 연동 추론
```bash
# 7대 평가지표 테스트셋 리포트 생성
PYTHONPATH=/home/antigravity/crux_model /home/antigravity/crux_data/.venv/bin/python -m crux_model.eval.evaluator \
  --config configs/crux_base_120m.yaml \
  --checkpoint /home/antigravity/crux_runs/base_120m/ckpt_best.pt \
  --split test --max-batches 512

# 통역사 vLLM 서버(별도 GPU 또는 24GB 1장) 띄운 뒤 연동 실행
# vllm serve KRAFTON/Raon-1-mini --port 8000
PYTHONPATH=/home/antigravity/crux_model /home/antigravity/crux_data/.venv/bin/python scripts/run_demo_inference.py \
  --config configs/crux_base_120m.yaml \
  --checkpoint /home/antigravity/crux_runs/base_120m/ckpt_best.pt \
  --index-dir /home/antigravity/crux_runs/base_120m/precedent_index \
  --translator-url http://localhost:8000/v1 \
  --translator-model KRAFTON/Raon-1-mini \
  --lang ko
```
