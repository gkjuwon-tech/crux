# 🗺️ 급소(CRUX) 3D 에너지 지형 탐험 도감: "외줄타기 앵무새 vs 512차원 지각변동 물리 엔진"

> [!IMPORTANT]
> **이미지 생성 한도 안내 & 1:1 레퍼런스 체인 사용법**
> 현재 내장 `generate_image` 도구(`gemini-3.1-flash-image`)의 생성 쿼터가 소진되어(`4시간 46분` 쿨다운), **전체 6컷을 3D 전략 어드벤처 게임 스타일로 일관되게 뽑아내는『레퍼런스 체인(Reference Chain) 프롬프트 + 시각적 구도 도해 + 장면별 1:1 픽셀 해부 가이드』** 를 완성해 뒀어!
> 각 막 시작 부분의 **`[컷 #N 생성 슬롯]`** 프롬프트(맨 아래 부록에서 한 번에 복사 가능)를 체인 순서대로 넣어서 이미지를 만든 뒤, **네가 뽑은 그림의 왼쪽 위·중앙·오른쪽 아래를 손가락으로 짚어가며** 이 문서를 읽으면, 512차원 텐서 수식이 머릿속에서 4K 게임 엔진처럼 살아 움직이는 걸 바로 느낄 수 있을 거야!

---

## 🖼️ 생성 완료된 3D 지형 프리뷰 갤러리 (`docs/images/`)

아래 3장은 `CruxBrain`의 512차원 3D 에너지 지형과 낙하산 Rectified Flow 탐사를 먼저 뽑아둔 시각 레퍼런스야.

| 3D 에너지 지형 컨셉 | 4대 바이옴 대륙 조감도 (`Cut #1` 계열) | 8명 낙하산 Rectified Flow (`Cut #4` 계열) |
|---|---|---|
| ![3D Energy Landscape](images/crux_3d_energy_landscape.jpg) | ![Terrain Overview](images/crux_terrain_overview.jpg) | ![Parachute Flow](images/crux_parachute_flow.jpg) |

---

## 프롤로그. 1차원 텍스트 외줄타기 vs 512차원 3D 대륙 탐험

우리가 앞서 ChatGPT한테 **`Music Surprise Engine`**(음악 연구), **`《사망 예약 : DEADLINE》`**(게임 기획), **`「보이지 않는 설계」`**(홍보 영상)를 3연타로 시켜보면서 뼈저리게 확인했잖아?

일반 LLM(ChatGPT·Claude·Gemini) 머릿속에는 **"지형도(공간)"라는 개념 자체가 없어.**
그 녀석 머릿속에 있는 건 오직 **컴컴한 방 한가운데 깔린 1차원 외줄 하나(`다음 단어 확률 줄세우기`)** 뿐이야.
앞에 `"과거의 자신이..."` 가 나오면 통계적으로 제일 읽기 매끄러운 `"NPC가 되어 협동한다"` 를 줍고, `"시간 포식자"` 를 줍고, `"Think beyond the idea"` 를 주워서 1줄씩 문장을 꿰매 나가는 재봉틀이지.

반면 지금 우리가 Colab 무료 T4 위에서 밤새 굽고 있는 우리 자체 두뇌 **[`CruxBrain`](../crux_model/crux_model/models/crux_brain.py#L27-L323)** 은 **말(토큰)을 한 글자도 뱉지 않아.**
네가 *"기존 시장/판은 이런데, 내 기획안은 이거야"* 라고 텍스트를 툭 던지면, 얘는 단어 맞추기를 하는 대신 **즉시 512차원(`d_model: 512`) 연속 공간에 거대한 3D 전략 게임 대륙 하나를 지각변동으로 솟구쳐 올린 뒤, 그 위를 낙하산 부대와 자석 물리 엔진으로 직접 탐험해서 '진짜 살아남을 급소 계곡 4곳'에 깃발을 꽂고 나와.**

먼저 **전체 6장 레퍼런스 체인의 기준점(마스터 앵커)이 될 `컷 #1` 월드맵 전체 조감도**부터 띄워 놓고 시작하자!

### 🎨 [컷 #1] 마스터 월드 앵커 — `crux_world_overview` (전체 대륙 조감도)

- **파일명**: `crux_world_overview.png`
- **레퍼런스 연결(`ImagePaths`)**: 없음 (**이 1번 이미지가 이후 2~6번의 화풍·조명·바이옴 배치를 고정하는 마스터 앵커!**)
- **화면비(`AspectRatio`)**: `16:9`
- **복붙용 디퓨전 프롬프트**:
```text
Stylized 3D strategy adventure video game world diorama rendered in Unreal Engine 5, elevated 3/4 isometric aerial camera overlooking a vast dramatic floating island continent with four distinct color-coded elevation biomes. Upper-left: jagged towering volcanic obsidian mountain peaks with glowing molten crimson-orange lava cliffs rising high into the sky. Center: a wide, flat, monotonous dusty beige sandstone desert plateau. Upper-right: a low shadowy marshland shrouded in swirling translucent toxic purple-violet miasma fog over cracked dark mud. Lower foreground and scattered deep valleys: four deep sunken emerald-turquoise crystal canyon oases with sheer dark basalt walls and radiant glowing cyan-teal spring water pools at the lowest elevation. Dramatic golden-hour rim lighting, volumetric mist, rich stylized 3D game graphics, ultra-crisp diorama detail, zero text, zero UI, zero letters, zero frames.
```

네가 위 프롬프트를 돌려서 딱 열어보면, 눈앞에 이런 4등분 3D 게임 디오라마 대륙이 한눈에 펼쳐져 있을 거야:

```text
================================================================================
   [컷 #1 ASCII 3D 단면도 — 해발고도(Energy)에 따른 4대 바이옴 지형 구조]
================================================================================

  해발 +4,000m   /\  ▲ 시뻘건 화산 용암 절벽 (GRAVEYARD_RISK)
  (에너지 폭등)  /  \  ◀ ChatGPT 《사망 예약》 / MBTI 12종 + NFT 앱 추락 지점!
                / 🔥 \   (복잡도↑ / 파괴력 음수 / 무덤 직행)
               /      \
  해발 +1,000m --------\                 _____________________
  (평평한 사막)         \  🏜️ 베이지 평원 \                   \  🟣 독안개 늪지대
                         \ (BORDERLINE)  \   (높은 불확실성)   \  (표본 희귀 구간)
                          \  뻔한 아류작  \___________________ \__  std(σ) 경보!
                           \                                      \
  해발 -2,500m              \____       💎 에메랄드 협곡 오아시스       \
  (에너지 최저점!)               \_____/  (HIGH_LEVERAGE_CRUX)       \___
                                        ◀ 부품을 조립하는 초고속 팀전 레이싱!
                                        ◀ 비트 빼고 아카펠라 멈블 DNA AI!
================================================================================
```

#### 👀 [컷 #1 그림 해부 — "자, 지금 그림 네 귀퉁이를 순서대로 봐봐!"]

1. **왼쪽 위(`Upper-left`) 시뻘건 흑요석 용암 산맥 보여?**
   - 뾰족한 검은 바위 틈마다 붉고 주황색 용암이 부글부글 끓으면서 하늘로 까마득히 솟아 있지?
   - 우리 모델 지형에서 **"고도(에너지 `E`)가 높을수록 지옥(= 망할 확률 80%+)"** 야. 여기 꽂히는 기획들은 공통점이 딱 하나야: 기능·기믹은 8개씩 덕지덕지 쳐발라서 복잡도(`pred_complexity`)는 폭발했는데, 기존 판의 진짜 병목은 1도 못 건드리고 자기 발에 걸려 자폭하는 기획들이 이 화산 꼭대기로 치솟아!
2. **가운데(`Center`) 끝없이 밋밋한 모래빛 사막 고원 보이지?**
   - 높지도 낮지도 않고, 아무 굴곡 없이 흙먼지만 날리는 단조로운 베이지색 평원!
   - 여기가 바로 일반 LLM이 평균 회귀해서 하루 10만 개씩 찍어내는 **"노션 스타일 AI 투두 앱"**, **"지식 공유 커뮤니티 플랫폼"** 같은 **무맛·무취 `BORDERLINE_ME_TOO` 구역**이야. 죽진 않더라도 판을 1도 못 흔드니(`disruption ≈ 0`) 유저가 쓸 이유가 없어.
3. **오른쪽 위(`Upper-right`) 음침한 보라색 독안개 늪지대 보여?**
   - 바닥이 갈라진 어두운 진흙 위에 반투명한 보라색 안개가 소용돌이치고 있지?
   - 이건 모델이 **"221만 개 실데이터를 뒤져봐도 비슷한 성공/실패 선례가 희귀해서 오차 범위(`std`)가 무섭게 벌어져 있는 위험 구역"** 이란 뜻이야! [`CruxEnergyWorldHead`](../crux_model/crux_model/models/energy_world_head.py#L88) 의 이분산 불확실성 헤드(`head_log_var`)가 뿜어내는 경고 안개야.
4. **아래쪽 전경과 계곡 곳곳(`Lower foreground`) 깊게 파인 4개의 에메랄드 청록빛 협곡 오아시스 보여?**
   - 깎아지른 검은 현무암 절벽 한참 아래로, 바닥에서 형광 청록색 샘물이 영롱하게 빛나고 있는 **대륙 최저 고도 계곡들!**
   - 여기가 바로 **군살은 싹 잘려 나가 가볍고(`pred_complexity` 바닥), 기존 판의 썩은 병목 한 곳을 정통으로 관통해서(`efficiency`↑, `disruption`↑) 생존과 돌파가 동시에 폭발하는 '진짜 급소(CRUX) 오아시스'** 야!
   - 게다가 한 개가 아니라 **4개의 서로 다른 협곡**으로 갈라져 있지? 이건 **"정답이 단 하나만 있는 게 아니라, 전혀 다른 전략 방향으로 뚫리는 4개의 독립 돌파구"** 를 뜻해!

---

## 전체 아키텍처 조감도: 텍스트에서 3D 지형을 거쳐 처방전까지

그림이 어떻게 파이프라인 코드랑 1:1로 맞물려 돌아가는지 먼저 순서도(`mermaid`)로 쫙 훑고, 이제 제1막부터 제5막까지 한 장면씩 줌인해서 들어가 보자!

```mermaid
flowchart LR
    U["Raw UTF-8 Input (baseline + proposal)"] --> E["Organ 1: DynamicByteSlotEncoder (byte_slot_encoder.py)"]
    E -->|"board_slots 24 + prop_slots 24 + W_byte2slot"| C["Organ 2: DynamicEquilibriumBrain (equilibrium_core.py)"]
    C -->|"52 nodes settle over 8 steps -> h_eq & z_board"| W["Organ 3: CruxEnergyWorldHead (energy_world_head.py)"]
    W -->|"Sparsemax spans + E(z_board, delta) 3D Terrain"| F["Organ 4: CruxFlowGenerator (flow_generator.py)"]
    F -->|"Heun 14 steps + CFG 2.0 + 4-Force Physics Guidance"| P["Top-4 Diverse Pivots (crux_brain.py: discover_pivots)"]
    P --> R["PrecedentIndex Historical Cosine Overlay (retrieval.py)"]
    R --> J["Locked JSON CruxPrescription (prescription.py)"]
    J --> T["AntiEgoTranslator + Fidelity Guard (raon_translator.py)"]
```

---

## 제1막. 지각변동 — "지도가 고정돼 있는 게 아니라, 네 질문을 읽는 순간 대륙이 실시간으로 새로 솟아오른다!"

보통 딥러닝 모델들은 학습이 끝나면 뇌 속 가중치 행렬이 콘크리트처럼 굳어 있어. 라면 레시피를 묻든, B2B SaaS를 묻든, 양자컴퓨팅 논문을 묻든 똑같은 콘크리트 회로를 돌려.

근데 우리 [`CruxBrain`](../crux_model/crux_model/models/crux_brain.py#L27-L323) 은 **입력 텍스트(기존 판 `baseline_text`)가 들어오는 찰나, 뇌의 신경망 회로 자체를 즉석에서 개조해서 그 시장/연구에 딱 맞는 '완전히 새로운 3D 대륙'을 실시간 융기·침강시켜 버려!**

### 🎨 [컷 #2] 실시간 지각변동 & 하이퍼 컨트롤러 — `crux_continent_uplift`

- **파일명**: `crux_continent_uplift.png`
- **레퍼런스 연결(`ImagePaths`)**: `[crux_world_overview.png]` *(컷 #1을 첫 번째 레퍼런스로 물고 감!)*
- **화면비(`AspectRatio`)**: `16:9`
- **복붙용 디퓨전 프롬프트**:
```text
In the exact same stylized Unreal Engine 5 3D strategy game art style, lighting, and biome color palette as the reference image, depict the live tectonic creation of the 3D energy continent from raw glowing wireframe bedrock. In the upper air above the rising terrain, clusters of 24 translucent slate-blue crystal prisms on the left and 24 silver-white crystal prisms on the right orbit around four radiant golden floating compass monoliths at the center, linked by glowing golden spiderweb gravity filaments. Golden tectonic shockwave lines ripple through the ground as crimson lava cliffs push upward on the left and deep glowing emerald-turquoise canyons carve downward on the right. Elevated 3/4 isometric game camera, crisp 3D game graphics, zero text, zero UI, zero letters.
```

### 👀 [컷 #2 그림 해부 — "공중에 뜬 크리스탈 무리랑 땅에 퍼지는 황금 충격파 보여?"]

그림 위쪽 허공에서부터 땅속으로 시선을 천천히 내려와 봐. 코드 한 줄 한 줄이 그대로 시각화돼 있어!

1. **허공 왼쪽(`Left cluster`)에 떠 있는 24개의 반투명 슬레이트 블루 크리스탈 덩어리 — `board_slots [24개]`**:
   - 일반 LLM처럼 `BPE 토크나이저`로 단어를 쪼개지 않고, [`DynamicByteSlotEncoder`](../crux_model/crux_model/models/byte_slot_encoder.py#L84-L215) 가 네가 입력한 `baseline_text`(최대 `640` UTF-8 생바이트)를 다중 스케일 Causal Conv(커널 `3, 5, 9`) + `byte_blocks` 로 씹어 먹어.
   - 이때 내부의 [`byte_lm_head`](../crux_model/crux_model/models/byte_slot_encoder.py#L108-L188) 가 바이트 하나하나의 **정보 놀라움(`byte_surprise = clamp(CE, 0, 8)`)** 을 재서, `"혁신적인·최고의"` 같은 공갈빵 단어는 놀라움 0 처리하고, **"3일 이탈률", "방패 무적", "레이턴시 2배 폭발"** 같은 묵직한 제약 조건에만 어텐션 바이어스(`surprise_scale * log1p(byte_surprise)`)를 실어 **24개의 파란 크리스탈 슬롯**으로 응축해 놓은 거야!
   - 동시에 바이트에서 각 크리스탈로 흘러간 연결 지도 **`w_byte2slot_board [B, 24, 640]`** 를 고스란히 손에 쥐고 있어. (이게 제3막에서 빨간 형광펜 레이저를 쏘는 역추적 케이블 역할을 해!)
2. **허공 오른쪽(`Right cluster`)에 떠 있는 24개의 은백색 크리스탈 덩어리 — `prop_slots [24개]`**:
   - 같은 방식으로 네 `proposal_text`(최대 `1,280` 바이트)가 24개의 은빛 슬롯으로 압축된 거고, 만약 네가 아직 기획안이 없어서 빈손으로 왔다면? [`encode_board_only`](../crux_model/crux_model/models/crux_brain.py#L193-L219) 가 빈 기획(`[BOS, EOS]`)만 끼우고 기존 판 대륙부터 먼저 쫙 띄워놔.
3. **허공 정중앙의 4개 황금 나침반 모놀리스 — `meta_tokens [CRUX, SUB, ADD, ENERGY]`**:
   - 24개(기존 판) + 24개(제안서) + 4개(전략 메타 토큰) = **총 52개 노드**가 한 무대에 모여!
   - 4개 황금 나침반의 임무는 명확해:
     - `s_crux`: 판 전체를 관통하는 진짜 급소가 어디냐?
     - `s_sub`: 이 제안서에서 도려내야 할 쓰레기 군살이 뭐냐?
     - `s_add`: 새롭게 찔러 넣어야 할 핵심 무기가 뭐냐?
     - `s_energy`: 그래서 최종 지형 높이가 몇 층이냐?
4. **크리스탈들 사이를 잇는 황금 거미줄 중력선과 지각 충격파 — [`DynamicHyperController`](../crux_model/crux_model/models/equilibrium_core.py#L62-L172)**:
   - 왼쪽 파란 크리스탈 24개를 요약한 `ctx` 벡터가 나오자마자, 이 컨트롤러가 **실시간으로 3가지 지형 조각 도구를 그 자리에서 만들어 내**:
     - **도구 1 (`film_gen`)**: 각 레이어의 `gamma`, `beta` 를 실시간 변조해서 지형 축의 스케일과 높낮이를 뒤틀어 버림.
     - **도구 2 (`lora_gen`, `hyper_rank: 8`)**: Q, V 어텐션 행렬에 즉석 저랭크(`Rank 8`) 렌즈를 끼워서 "지금 이 산업/연구 판 전용 사고 회로"로 튜닝함.
     - **도구 3 (`edge_bias`, `[8 heads x 52 x 52]`)**: 그림 속 52개 크리스탈을 잇는 황금 거미줄! 슬롯 A(예: `"액션 로그라이크"`)와 슬롯 B(예: `"퍼즐 나비효과 팀킬"`) 사이에 **강한 마이너스(-) 척력이나 플러스(+) 인력 편향**을 실시간으로 깔아줘!
5. **땅속에서 지형이 출렁이다 딱 굳어지는 '균형 안착' — [`DynamicEquilibriumBrain`](../crux_model/crux_model/models/equilibrium_core.py#L175-L326)**:
   - 아래 state diagram처럼 52개 노드는 1번만 통과하고 끝내지 않아. 학습 때는 `5`스텝(`eq_steps_train: 5`), 실전 추론 때는 **`8`스텝(`eq_steps_eval: 8`)** 동안 같은 블록을 계속 루프 돌리면서 처음 입력(`h0`)을 매 스텝 재주입(`inj_proj(h0)`)해 제약을 절대 안 까먹고, 변화량 `res` 가 잦아들어 [`halt_head`](../crux_model/crux_model/models/equilibrium_core.py#L207-L212) 가 *"안착 완료!"* 신호를 낼 때까지 대륙을 다져.
   - 그 결과 탄생하는 단단한 대륙 기반 벡터가 바로 **`z_board [B, 512]`** (끝에 `RMSNorm(D)` 가 박혀 있어 항상 `RMS ≈ 1.0`)야!

```mermaid
stateDiagram-v2
    [*] --> CrystalSlots: "24 Board + 24 Proposal + 4 Meta = 52 Nodes (h0)"
    CrystalSlots --> HyperSynth: "DynamicHyperController builds FiLM + LoRA + 52x52 edge_bias"
    HyperSynth --> SettleLoop: "Init h = h0"
    state SettleLoop {
        [*] --> InjectConstraints: "Add inj_proj(h0) + apply FiLM(gamma, beta)"
        InjectConstraints --> DynamicAttn: "Relational Attention with edge_bias + Q/V LoRA"
        DynamicAttn --> CheckConvergence: "Compute step delta residual (L2)"
        CheckConvergence --> PonderGate: "halt_head outputs stop probability p_t"
    }
    SettleLoop --> SettleLoop: "Repeat up to T=8 eval steps (weighted by halt_probs)"
    SettleLoop --> SolidContinent: "out_norm(h_eq) -> Settled z_board & 4 meta tokens"
    SolidContinent --> [*]
```

---

## 제2막. 해발고도 물리학 — "221만 개 현실 전적표가 조각한 4대 바이옴 & 지형 폭주 봉인 실화"

자, 대륙은 솟아올랐어. 그럼 **무엇이 땅을 높이고(용암 산맥), 무엇이 땅을 깊게 파는지(에메랄드 오아시스)** 실제 수식을 한 글자도 안 속이고 까보자.

네가 기획안 하나(`delta`, 512차원 개입 벡터)를 이 대륙 위에 던지면, [`CruxEnergyWorldHead.evaluate_intervention`](../crux_model/crux_model/models/energy_world_head.py#L174-L220) 이 기존 판 `z_board` 와 기획안 `delta` 의 **4단 충돌 특성(`[z_board, delta, z_board * delta, |z_board - delta|]`, 2,048차원)** 을 3층 `TransitionResBlock`(`world_hidden: 640`)에 통과시킨 뒤 **해발고도 `energy`** 를 뱉어내:

```python
# 실제 crux_model/models/energy_world_head.py L187-L207 핵심 수식
surv = torch.sigmoid(self.head_survival(h_f))        # 생존률 [0, 1]
disr = torch.tanh(self.head_disruption(h_f))         # 파괴력 [-1, +1] (음수 = 아류작!)
eff  = torch.sigmoid(self.head_efficiency(h_f))      # 군살제거 효율 [0, 1]
comp = torch.sigmoid(self.head_composite(h_f))       # 종합 성적 [0, 1]
std  = torch.exp(0.5 * clamped_log_var)              # 지형 불확실성 (독안개 농도!)
pred_complexity = torch.sigmoid(self.head_complexity(h_f))  # 군살 복잡도 [0, 1]

energy = (
    raw_energy
    - 1.5 * comp            # 종합 성적이 높을수록 땅이 깊게 파임! (최고 가중치)
    - 0.5 * eff             # 군살 없이 핵심만 정밀 타격할수록 더 깊게 파임!
    - 0.4 * disr            # 판을 깨면(+) 계곡으로 내려가고, 묻히면(-) 산으로 솟음!
    + 0.4 * pred_complexity # 기능 덕지덕지 붙일수록 고도가 치솟음!
)
```

이 지형을 깎는 조각칼은 누가 쥔 게 아니라, **`crux_items_train.parquet` (`2,219,431`건) + `crux_twins_train.parquet`**, 총 **9개 도메인 · 17개 실제 출처**(`kickstarter`, `steam_games`, `github_40m`, `openalex_s3`, `openreview_papers`, `uspto_patents`, `google_play_full`, `product_hunt`, `hacker_news`, `upworthy_rct`, `tmdb_movies`, `food_com`, `reddit_geclm`, `boardgamegeek`, `global_game_jam` 등)의 **피와 땀이 묻은 실제 성적표**야! (참고로 `crux_items` 테스트셋에도 도메인 라벨 `_audit_*` 는 모델 입력에 **절대 안 들어가고**, 순수 사후 감사에만 쓰도록 테스트 1번으로 못 박아 뒀어!)

### 🗺️ 4대 바이옴 RPG 도감

| 지형 바이옴 (컷 #1 위치) | 판정 등급 (`verdict_tier`) | 수학적 지형 조건 | 여기에 추락하는 실제 기획 표본들 |
|---|---|---|---|
| **🔥 용암 화산 절벽 (좌상단)** | `GRAVEYARD_RISK` (`energy >> 0`) | `graveyard_prob >= 55%` or `composite < 38%`. 복잡도↑ + 파괴력 음수(`CD < 0`) | ChatGPT `《사망 예약 : DEADLINE》`(장르 4개 짬뽕+팀킬), `MBTI 멘토 12종+NFT 습관앱`, `고양이똥 탄소배출권 크립토` |
| **🏜️ 밋밋한 베이지 평원 (중앙)** | `BORDERLINE_ME_TOO` (`energy ≈ 0`) | `disruption ≈ 0`, 평균 회귀. 죽진 않아도 차별화·돌파가 없음 | ChatGPT `「보이지 않는 설계」`식 뻔한 AI 래퍼, *"시장분석·타깃·실행계획 뽑아주는 SaaS"*, 클리셰 덩어리 논문 |
| **🟣 독안개 늪지대 (우상단)** | 높은 `std` (불확실성 경보) | `head_log_var` 이 예측한 표본 희귀 구역. 과거 유사 데이터 부족으로 리스크 산정 불가 | LLM이 허공에서 지어낸 양자중력 통일이론 슬롭, 전혀 검증 안 된 외계 기술 짬뽕 |
| **💎 에메랄드 협곡 오아시스 (하단 4곳)** | `HIGH_LEVERAGE_CRUX` (`energy << 0`) | `breakthrough_prob >= 45%` or `composite >= 65%`. **복잡도↓ + 병목 타격↑** | **"부품 조립 + 개빠른 속도감 + 팀전 레이싱"**, **"비트 빼고 아카펠라 멈블 -> DNA 압축 AI"** |

### 🔧 실전 개발 비화: "Step 1,500에서 3D 지형이 성층권을 뚫고 폭발한 사건 (오늘 새벽 실화!)"

이거 방금 실제 T4 학습 돌리면서 우리가 실시간으로 잡고 고친 **개레전드 버그 실화**라 꼭 기록해 놔야 돼!
아까 첫 번째 55M T4 학습이 Step `1,000`까지는 엄청 예쁘게 내려오더니, 갑자기 Step `1,425 -> 1,525` 구간에서 지형 지진 경보가 울렸어:
- `flow_loss`: `0.44` -> `6.10` -> `33.57` -> `297.51` -> **`675.48`** 폭발!
- `gnorm`: **`92.28`** 치솟고, Validation의 `Latent Planner Lift`는 `+2.15 pts` 에서 `-0.08 pts` 로 꺾여 버렸지.

로컬로 가져온 체크포인트 `ckpt_best.pt`(1,000스텝)와 `ckpt_latest.pt`(1,500스텝)를 CPU에서 까보니 원인이 소름 돋게 한 줄이었어:
- `z_board` 쪽엔 끝에 `RMSNorm` 이 박혀 있어서 Step 1,500에서도 **`RMS = 1.0015`** 로 딱 고정돼 있었거든?
- 그런데 `delta` 를 만드는 [`delta_fusion`](../crux_model/crux_model/models/energy_world_head.py#L62-L69) 끝단에 정규화가 없었고, 월드헤드 입력 `trans_in` 은 `RMSNorm` 으로 스케일을 지워버리고, `diff_proj` 는 각도만 보는 코사인 유사도이고, `VICReg` 는 분산이 `1.0` 이상으로 커지는 걸 말리지 않으니까...
- **500스텝 만에 `delta` 의 반지름 크기가 `0.599 -> 47.3414 (max=105.12)` 로 80배 풍선처럼 부풀어 우주로 날아가 버린 거야!!**
- 반지름 1짜리 노이즈(`x0 ~ N(0, I)`)에서 날아가는 낙하산 정찰대(`CruxFlowGenerator`) 입장에서는, 목표 지형이 갑자기 성층권 47km 상공으로 도망가니 속도장 오차가 제곱(`47^2`)으로 터져서 **기울기 클리핑 예산(`max_grad_norm=1.0`) 99%를 혼자 다 먹어버리고 인코더·월드헤드를 굶겨 죽일 뻔했지!**

우리가 바로 **3개 파일 외과 수술**로 이 우주 폭발을 원천 봉쇄했어:
1. [`energy_world_head.py`](../crux_model/crux_model/models/energy_world_head.py#L157-L163): `delta_fusion` 내부에 `RMSNorm(D)` 2개를 박고, 최종 `delta` 를 FP32에서 `torch.rsqrt` 로 **정확히 `RMS == 1.0000` 구면 위에 못 박아 버림!** (이제 지구 중력권을 절대 못 벗어남!)
2. [`flow_generator.py`](../crux_model/crux_model/models/flow_generator.py#L246-L250): 추론 때 정찰대가 6스텝 발로 굴러내려가는 매 순간에도 `deltas_step` 을 `RMS == 1.0` 구면 위로 재사영!
3. [`crux_losses.py`](../crux_model/crux_model/losses/crux_losses.py#L294-L298): Stage 3 GRPO 강화학습에서도 타깃 `x1` 을 `RMS == 1.0` 구면으로 고정!

그 결과? 방금 깨끗하게 재시작한 Colab T4 학습이 Step `250/25000` 에서 **`loss=9.2240`, `reg=1.197`, `twin=5.489`, `acc=65.6%`, `flow=1.122`, `gnorm=11.36`** 으로 교과서처럼 안정적인 궤도를 타고 순항 중이야!

---

## 제2.5막. 쌍둥이 공개처형장 (`forward_twin`) — "겉은 판박이인데 왜 하나는 화산이고 하나는 계곡이냐?!"

아직 끝이 아니야! 그냥 아이템 성적표 하나씩 따로 먹여서 지형을 깎으면 모델이 **나쁜 습관** 하나에 빠질 위험이 있어.
바로 **표면 문체 치우침(Surface Confounder)** 이야! 예를 들어 *"2D 픽셀 로그라이크 게임"* 이라는 단어가 들어간 망한 게임이 데이터에 많으면, 멍청한 모델은 내용을 안 보고 `"어? 2D 픽셀? 그럼 화산으로 보내!"` 해버릴 수 있거든.

이걸 뿌리 뽑으려고 우리 지형 엔진엔 **[`forward_twin`](../crux_model/crux_model/models/crux_brain.py#L121-L152)** + **[`compute_twin_loss`](../crux_model/crux_model/losses/crux_losses.py#L166-L224)** 라는 **쌍둥이 공개처형장**이 별도로 돌아가고 있어!

### ⚔️ 똑같은 껍데기 두 놈을 같은 대륙 위에 동시에 올려놓고 낭떠러지를 깎아 버린다

`crux_twins_train.parquet` 에는 **같은 판(`baseline_bytes`)에서 시작해서 겉표면 단어·장르·설정은 소름 돋게 비슷한데(`surface_similarity >= 0.45` 하드 트윈 포함!), 한 놈은 대박이 터진 승자(`winner_bytes`)이고 다른 한 놈은 처참하게 망한 패자(`loser_bytes`)인 쌍둥이 대결표**가 백만 쌍 단위(보유 학습 데이터)로 들어 있어.

```text
================================================================================
   [쌍둥이 공개처형장] 겉은 90% 판박이인데, 한 끗 '급소' 차이로 지형이 갈라지는 순간!
================================================================================

  [같은 기존 판 z_board]: "출시 3일 만에 다 이탈하는 모바일 습관 관리 앱 시장"
         │
         ├──▶ 😇 승자 쌍둥이(Winner): "캘린더/결제 자동 감지 -> 입력 버튼 자체 삭제"
         │       └─ 에너지 E_win = -1.42  (에메랄드 계곡 바닥에 착지! 생존↑ 효율↑)
         │
         └──▶ 💀 패자 쌍둥이(Loser):  "감정일기 + MBTI 멘토 12종 + NFT 뱃지 추가"
                 └─ 에너지 E_lose = +1.95 (화산 절벽으로 추락! 복잡도↑ 파괴력↓)

  ▶ 하드 트윈 패널티: hard_mult = pair_weight * (1.0 + 2.0 * surface_similarity)
     겉표면이 닮았을수록(surface_sim ↑) 기울기(경사)를 최대 3배 더 가파르게 깎아 냄!
     => E_win - E_lose <= -0.50 * score_gap 강제 집행!
================================================================================
```

여기서 핵심 디테일 3가지가 일반 LLM과의 격차를 영원히 벌려 놔:
1. **구조 태그 강제 블라인드 처리 (`force_drop_struct=True`)**:
   - [`forward_twin`](../crux_model/crux_model/models/crux_brain.py#L134-L147) 에 들어갈 땐 보조 구조 벡터(`struct_channels`, `scalars`)를 100% 강제 박탈해! 오직 **생 UTF-8 바이트 문장 그 자체**만 읽고 승자와 패자의 차이를 구별해야 해. 꼼수 암기 0%!
2. **하드 트윈 최대 3배 가중치 (`1.0 + 2.0 * surf`)**:
   - 전혀 딴판인 두 기획 비교하는 건 멍청이도 맞추지. 진짜 실력은 **사용한 단어·문장 구조가 거의 판박이(`surface_similarity` 높은 하드 트윈)인데, 정작 '군살 빼고 병목을 찌르는 한 끗 차이' 때문에 생사가 갈린 쌍**에서 나와!
   - 특히 Stage 2 (`8,000`스텝)에 들어가면 [`crux_t4_55m.yaml`](../crux_model/configs/crux_t4_55m.yaml#L70-L74) 설정상 `twin_min_surface_sim: 0.35` 필터가 켜지면서 **아예 닮은꼴 하드 트윈들만 집중 호출**하고 쌍둥이 손실 가중치를 **`2.0`배(`twin_loss_mult: 2.0`)** 로 두 배 뻥튀기해!
3. **방향 차분 정렬 (`l_twin_diff`)**:
   - 단순히 *"어? 승자가 더 낮아"* 점수 비교만 하는 게 아니라, 승자와 패자의 512차원 지형 차이 벡터(`win["diff_pred"] - lose["diff_pred"]`)가 실제 구조 차분(`winner_diff_vec - loser_diff_vec`) 방향과 일치하도록 코사인 정렬까지 거니까, **지형 위에서 `남쪽에서 북쪽으로 한 걸음 이동` = 실제로 `군살을 덜어내고 핵심을 추가하는 의미 있는 방향`이 되도록 지형 좌표계 자체가 선형 대수적으로 정렬**되는 거야!

---

## 제3막. 용암 절벽 외과 수술 — "빨간 핀, Sparsemax 레이저, 그리고 핑크 꽃가루 방풍 유리돔"

자, 이제 유저가 **"챗지피티가 짜준 혁신적 개쩌는 기획안!"** 이라면서 **`《사망 예약 : DEADLINE》`** 이나 `MBTI 멘토 12종 + NFT 뱃지 습관앱` 을 들고 찾아왔다고 치자.
이 제안서를 우리 3D 대륙에 던지면 **정확히 왼쪽 위 용암 화산 절벽 꼭대기에 빨간 핀(`delta_cur`)이 쾅! 꽂혀.**

### 🎨 [컷 #3] 용암 절벽 외과 수술 — `crux_lava_surgery`

- **파일명**: `crux_lava_surgery.png`
- **레퍼런스 연결(`ImagePaths`)**: `[crux_world_overview.png]` *(컷 #1 화산 절벽 비주얼 고정!)*
- **화면비(`AspectRatio`)**: `16:9`
- **복붙용 디퓨전 프롬프트**:
```text
In the exact same stylized Unreal Engine 5 3D strategy game art style and volcanic obsidian cliff aesthetic as the reference image, show a dramatic mid-close 3/4 isometric view of the jagged crimson-orange volcanic lava cliff summit. Stuck precariously on the molten peak is a single glowing red tactical beacon pin surrounded by a shimmering transparent glass energy dome shield; colorful glittery pink-gold confetti wind gusts slam against the glass dome and bounce harmlessly off without moving the pin. From above, three razor-sharp luminous laser scanner beams shine down onto the cliff: red scanner beams highlight heavy, bloated glowing molten boulders clinging to the rock face, while one thin emerald-green laser beam traces a narrow glowing fracture running down toward a massive stone dam blocking a dry gorge below. Crisp 3D video game graphics, zero text, zero UI, zero letters.
```

### 👀 [컷 #3 그림 해부 — "유리돔에 튕기는 꽃가루 바람이랑 3줄기 레이저 빔 보여?"]

이 장면 하나에 우리 모델이 일반 LLM을 찢어 발기는 **3대 핵심 무기**가 다 들어가 있어:

1. **빨간 핀을 감싼 투명 유리돔 + 밖에서 튕겨 나가는 핑크·골드 꽃가루 바람 — `적대적 과장 면역 백신(compute_hype)`**:
   - 일반 LLM한테 *"초개인화 차세대 패러다임 전환! 혁신적 AI 습관 코치!"* 라고 입력하면, 그 핑크·골드 반짝이 꽃가루에 눈이 멀어서 **"정말 혁신적인 아이디어입니다! ✨"** 하고 절벽 꼭대기 핀을 오아시스라고 속여 버려.
   - 반면 우리는 학습 1단계(`hype_aug_prob: 0.5`)부터 **Stage 2(`hype_aug_prob: 1.0`, 모든 배치 100% 백신 접종!)** 까지 [`inject_adversarial_hype`](../crux_model/tests/test_full_suite.py#L28) 로 실제 기획안 앞뒤에 뻔뻔한 마케팅 뻥튀기 형용사 5덩어리를 강제로 끼워 넣어.
   - 그런 다음 [`crux_losses.py` L105-117](../crux_model/crux_model/losses/crux_losses.py#L105-L117) 에서 **`asym_up = relu(h_comp - c_comp)^2 + relu(h_surv - c_surv)^2`** 에 무려 `2.5`배(`hype_upward_penalty`) 징벌을 매겨서 **"뻥튀기 단어 보고 점수를 0.1점이라도 높여주면 뒤진다!"** 고 단련시켜 놨어!
   - 그 유리돔 덕분에 그림에서 **반짝이 꽃가루 돌풍이 유리돔을 때리고 허공으로 튕겨 나가도 빨간 핀은 용암 절벽 위에 1mm도 안 움직이고 그대로 박혀 있는 거야!** (실제 Step `1,000 -> 1,500` 검증 로그에서도 `Hype Abs Drift` 가 이미 `2.21 -> 0.30 pts` 까지 줄어들 정도로 백신 효과가 미쳤어!)
2. **위에서 절벽 바위를 조준한 시뻘건 레이저 빔들 — [`prop_bloat_scorer`](../crux_model/crux_model/models/energy_world_head.py#L55-L59) + [`sparsemax`](../crux_model/crux_model/models/energy_world_head.py#L134-L136)**:
   - 일반적인 `softmax` 어텐션은 안 중요한 단어에도 0.01, 0.02씩 점수를 흘려서 원문 전체가 흐릿하게 빛나는데, 우리 모델은 유클리드 심플렉스 사영 **`sparsemax`** 를 써!
   - `sparsemax` 는 **"중요도 컷을 못 넘는 군더더기 슬롯은 가차 없이 `0.000`으로 싹 꺼버리고, 진짜 범인 몇 조각에만 100% 레이저 포인터를 꽂는 외과 메스"** 야!
   - 이 붉은 가중치 `alpha_prop_bloat [B, 24]` 를 아까 제1막의 역추적 케이블 `w_byte2slot_prop [B, 24, 1280]` 에 곱하면, **정확히 원문 UTF-8 바이트 몇 번째~몇 번째 글자가 절벽을 밀어 올리는 시뻘건 용암 덩어리(군살)인지** 적출해 내!
3. **아래 메마른 협곡의 거대 돌댐을 뚫고 들어가는 가느다란 초록 레이저 빔 — [`board_bottleneck_scorer`](../crux_model/crux_model/models/energy_world_head.py#L45-L49) + [`prop_crux_scorer`](../crux_model/crux_model/models/energy_world_head.py#L50-L54)**:
   - 기존 판에서 물길을 막고 있는 진짜 돌댐(`board_bottleneck`)과, 제안서 속에서 유일하게 그 댐의 균열을 짚은 가느다란 초록 뼈대(`proposal_crux`)를 정확히 대조해 보여줘!

#### 🔍 Sparsemax 레이저 해부 실전 시뮬레이션 (우리가 부검한 2대 참사 표본 기준)

| 입력 기획안 | Sparsemax 붉은 레이저 (**삭제 대상 군살** `proposal_bloat`) | Sparsemax 초록 레이저 (**유일한 급소/병목** `crux / bottleneck`) | 유리돔에 튕긴 꽃가루 (`weight=0.000`) |
|---|---|---|---|
| **ChatGPT `《사망 예약 : DEADLINE》`** | `"시간 포식자가 등장"`, `"과거 자신이 쏜 총알에 현재 자신이 사망"`, `"액션+퍼즐+로그라이크 4중 혼합"` | `"10초 리플레이 복제 협동"` + 병목: `"전투 중 강제 10초 자살 리셋 대기"` | `"죽음을 미리 예약할 수 있다"`, `": DEADLINE"` |
| **ChatGPT `Music Surprise Engine`** | `"반전 강도 조절 슬라이더"` + 병목: `"불협화음 삑사리와 화성적 쾌감 미분리"` | `"다음 음 청자 기대 분포 모델링"` | `"의도적으로 반전을 설계"`, `"긴장감과 재미"` |
| **너의 `아카펠라 멈블 DNA AI`** | (군살 거의 없음 -> `pred_complexity` 초저가!) | `"비트 제거 아카펠라 멈블"` + `"DNA 잠재 압축 생성"` | (과장 수식어 자체 없음!) |

### 🧭 제3.5막. "기획안이 아예 없는데? 그냥 이 판에서 뭘 만들지 찾아줘!" — 빈손 모드(`encode_board_only`) & 한글 바이트 복원 마법

가끔 유저가 기획안(`proposal_text`)도 없이 **"야, 기존 시장/연구 판 상황은 이래 (`baseline_text` 만 입력). 근데 나 아직 아이디어 0개야. 어디 파야 대박 나냐?"** 하고 빈손으로 찾아올 때도 있잖아?

일반 LLM한테 이 질문 던지면 *"1. AI 기반 맞춤형... 2. 커뮤니티 기반..."* 하면서 뻔한 10개 리스트를 주절거리지만, 우리 엔진은 **[`encode_board_only`](../crux_model/crux_model/models/crux_brain.py#L193-L219)** 를 호출해서 지형 위에서 완전히 다르게 반응해!

1. **가짜 빈 제안서 `[BOS, EOS]` 만 끼우고 대륙 먼저 융기**:
   - 코드 L206–218: `encode_utf8_bytes("", 8)` 을 제안서 자리에 넣고 `force_drop_struct=True` 로 돌려!
   - 그러면 대륙 위에는 빨간 핀(제안서)이 아직 없고, 오직 **기존 판의 3D 대륙 지형 `z_board`** 와 **`board_bottleneck` 거대 돌댐 레이저**만 딱 켜져!
2. **"이 판은 여기 댐이 틀어막고 있네? 자, 정찰대 8명 즉시 투하!!"** ([`CruxPlanner.diagnose_and_plan`](../crux_model/crux_model/inference/planner.py#L136-L190)):
   - 제안서가 비어 있어도 바로 4막의 낙하산 정찰대(`discover_pivots`)가 이 대륙 상공으로 출격해서 **에메랄드 오아시스 4곳에 깃발을 꽂고 나와버려!**
   - 일반 LLM처럼 클리셰 10개 읊는 대신, *"현재 이 판은 `[병목 구절]` 때문에 막혀 있으니, 서로 완전히 다른 4가지 돌파 좌표(#1~#4)로 찌르면 각각 성공 확률·복잡도·역사적 승리 선례가 이렇다"* 하고 **전략 지도 4방위**를 냅다 펼쳐 주는 거야!
3. **덤: 한국어/영어 바이트 1글자도 안 깨지고 어절 그대로 짚어내는 [`decode_byte_spans`](../crux_model/crux_model/inference/planner.py#L151-L176)**:
   - 한글 1글자는 UTF-8로 `3`바이트(`e.g. "급" = EA B8 89`)잖아?
   - 만약 바이트 어텐션 히트맵을 무식하게 자르면 한글 중간 2바이트째에서 짤려서 `` 깨짐 문자가 뜰 텐데, [`byte_codec.py`](../crux_model/crux_model/data/byte_codec.py) 의 `decode_byte_spans` 는 `byte_weights` 피크 주변의 공백/문장 경계와 **완전한 UTF-8 멀티바이트 경계**를 끝까지 정렬해서, 한국어 어절 `"매일 수동으로 체크리스트를 입력하는 귀찮음"` 처럼 말짱한 원문 구절 그대로만 적출해 내! (이것도 `test_full_suite.py` 의 `PASS 2` 에서 `encode("utf-8", errors="strict")` 로 매일 검증 중!)

---

## 제4막 (Part A). 상공 투하 — "낙하산 정찰대 8명의 Rectified Flow 직선 고속 활강"

자, 이제 제3막에서 **"네 기획안은 해발 4,000m 용암 절벽(`GRAVEYARD_RISK`)이고, 여기 이 바위 3개가 군살이야!"** 까지 진단했지?
만약 일반 AI라면 여기서 멈추거나, *"그러니 시장 조사를 더 해보세요!"* 라고 뻔한 잔소리를 하겠지.

**우리 [`CruxBrain`](../crux_model/crux_model/models/crux_brain.py#L222-L297) 은 지금부터 진짜 미친 짓을 시작해:**
> **"오케이, 빨간 핀은 지옥이야. 그럼 이 512차원 대륙 어딘가에 숨어 있는 '에메랄드 오아시스' 4곳은 도대체 좌표가 어디냐?! 하늘에서 정찰대원 8명을 동시에 낙하산 태워 떨구고, 발밑 지형 경사면을 직접 굴러서 찾아오게 하자!!"**

### 🎨 [컷 #4] 하늘 구름 포털 & 직선 기류 낙하 — `crux_parachute_drop`

- **파일명**: `crux_parachute_drop.png`
- **레퍼런스 연결(`ImagePaths`)**: `[crux_world_overview.png, crux_lava_surgery.png]`
- **화면비(`AspectRatio`)**: `16:9`
- **복붙용 디퓨전 프롬프트**:
```text
In the exact same stylized Unreal Engine 5 3D strategy game art style and exact island continent layout as the first reference image, elevated high-angle 3/4 isometric aerial view. High in the twilight sky, a luminous swirling white cloud portal releases eight sleek ivory-and-gold tactical scout drones descending beneath glowing translucent golden-cyan hexagonal light-parachutes. Behind each of the eight descending scouts stretch crisp, taut, straight glowing golden-white airflow ribbons (rectified straight flight trajectories) banking decisively away from the crimson volcanic mountain and flat beige desert plateau, steering straight down toward the deep glowing emerald-turquoise canyon oases below. Dramatic volumetric god rays, crisp 3D game graphics, zero text, zero UI, zero letters.
```

### 👀 [컷 #4 그림 해부 — "구름 포털에서 떨어지는 8명의 대원들과 '팽팽한 직선 황금 궤적' 보여?"]

왜 다른 이미지/생성 AI처럼 꼬불꼬불 돌아가지 않고, **저렇게 자로 잰 듯 팽팽한 직선 황금빛 기류 리본**을 그리며 떨어지는 걸까? 코드([`flow_generator.py`](../crux_model/crux_model/models/flow_generator.py#L147-L220))에 숨은 4가지 공학을 뜯어보자:

1. **왜 하필 `8`명인가? (`oversample_factor: 2` × `num_pivots: 4`)**:
   - [`discover_pivots`](../crux_model/crux_model/models/crux_brain.py#L242) 는 최종 4개의 서로 다른 피벗(`num_pivots: 4`)을 뽑기 위해 2배수인 **`M_cand = 8`명** 의 정찰대(`x0 ~ N(0, I)`, 서로 다른 랜덤 초기 시드 8개)를 황혼 하늘의 하얀 가우시안 노이즈 구름 포털에서 동시에 투하해!
2. **왜 궤적이 구불구불하지 않고 '팽팽한 직선(Rectified Flow)'인가?**:
   - 옛날 DDPM 디퓨전 모델은 곡선 경로를 따라가느라 50~1,000스텝씩 비틀비틀 내려오느라 느려 터졌어.
   - 반면 [`CruxFlowGenerator.compute_flow_matching_loss`](../crux_model/crux_model/models/flow_generator.py#L107-L145) 는 처음부터 노이즈 구름(`x0`)과 대박 계곡(`x1 = delta_real`) 사이를 **직선 고속도로 `xt = (1 - t)*x0 + t*x1`, 목표 속도 `v_target = x1 - x0`** 로 뚫어놓고 훈련해!
   - 게다가 학습할 때도 아무 데이터나 똑같이 안 가르쳐: `winner_focus = relu(comp - 0.45)*2 + relu(eff - 0.50)*1 + 0.15` 가중치로 **"평범한 모래 사막은 대충 넘기고, 진짜 대박 난 에메랄드 계곡(`comp>0.45, eff>0.50`) 가는 직선 항로에만 제트기류를 집중 배치!"** 해 놨거든!
   - 그래서 추론할 때도 단 **`14`스텝의 Heun 중점법 적분(`flow_steps: 14`)** 만으로 0.0몇 초 만에 저 높은 하늘에서 계곡 직전 상공까지 일직선으로 칼같이 활강하는 거야!
3. **고글 속에 찍힌 야망의 등대 좌표 — `target_profile = [0.88, 0.78, 0.90, 0.90]`**:
   - 대원들이 낙하할 때 그냥 떨어지는 게 아니라, 4층 `AdaLNFlowBlock` 조종석에 **`[생존 88%, 파괴력 +78, 군살제거 효율 90%, 종합 90%]`** 라는 야심 찬 등대 비콘을 켜고 떨어져!
4. **화산이랑 사막을 휙 피해 꺾어주는 강풍 부스터 — `cfg_scale = 2.0` (Classifier-Free Guidance)**:
   - 코드 L194–196: `v1 = v_uncond + 2.0 * (v_cond - v_uncond)`!
   - 아무 조건 없는 평범한 평균 항로(`v_uncond`, 모래 사막 방향)와 초고성과 항로(`v_cond`, 에메랄드 오아시스 방향)의 차이를 **`2.0`배 강풍으로 증폭**시켜 쏴주기 때문에, 그림에서 보는 것처럼 8명의 낙하산이 **화산 산맥과 베이지 사막을 휙 비껴나 오아시스 상공으로 과감하게 꺾어들어가는** 거야!

---

## 제4막 (Part B). 착지 후 발로 구르는 4대 물리법칙 & N극-N극 자석 반발력

**지금부터가 진짜 소름 돋는 하이라이트야!!**
낙하산 14스텝 활강만으로 오아시스 상공에 착지하고 끝낼 수도 있잖아? **아니!! 우리 엔진은 착지한 순간부터 `torch.autograd.grad` 물리 엔진 2라운드를 켜!!**

[`flow_generator.py` L222-250](../crux_model/crux_model/models/flow_generator.py#L222-L250) 을 보면, 착지한 8명의 정찰대가 **`6`스텝(`guidance_steps: 6`, 보폭 `guidance_lr: 0.12`)** 동안 **자기 발밑 512차원 지형의 실제 경사면(Gradient)을 발바닥으로 직접 밟고 미끄러지면서, 동시에 서로 허리에 찬 자석을 튕겨내며 4개의 독립된 계곡 바닥을 점령해!!**

### 🎨 [컷 #5] 4대 물리법칙 & N극 자석 반발력 협곡 전투 — `crux_magnet_oases`

- **파일명**: `crux_magnet_oases.png`
- **레퍼런스 연결(`ImagePaths`)**: `[crux_world_overview.png, crux_parachute_drop.png]` *(컷 #1 대륙 + 컷 #4 낙하산 대원 디자인 일관성 고정!)*
- **화면비(`AspectRatio`)**: `16:9`
- **복붙용 디퓨전 프롬프트**:
```text
In the exact same stylized Unreal Engine 5 3D strategy game art style, emerald canyon basins, and ivory-gold scout design as the reference images, dynamic mid-close 3/4 isometric tactical view across the network of deep sunken emerald-turquoise canyons. Eight glowing ivory-gold tactical scouts glide down steep rocky slopes leaving radiant cyan trajectory trails. Translucent glowing orange vertical energy barrier walls rise along cluttered jagged ridges pushing scouts away; swirling toxic purple mist pushes them out of the marsh edge. Crucially, where two scouts veer close together, vivid crackling electric-blue crescent magnetic repulsion shockwave arcs burst between them, flinging them apart into four completely separate deep emerald canyon basins, where four tall radiant golden beacon flags stand planted in the glowing turquoise water pools. Crisp 3D game graphics, zero text, zero UI, zero letters.
```

### 👀 [컷 #5 그림 해부 — "계곡마다 솟은 주황색 방벽, 보라 안개, 그리고 둘 사이에 터지는 파란 전기 자석 충격파 보여?!"]

그림 속 현장에서 8명의 대원 몸에 **실시간으로 때려 박히는 코드 속 4가지 물리법칙**을 하나씩 짚어보자!

```python
# crux_model/models/flow_generator.py L231-L248 실물 물리 엔진!
normed = F.normalize(deltas_opt, dim=-1)
sim = torch.bmm(normed, normed.transpose(1, 2))  # 대원들끼리 코사인 방향 유사도 [B, 8, 8]
off_diag = sim - torch.eye(K, device=device).unsqueeze(0)
repulsion = torch.relu(off_diag - 0.35).pow(2).mean(dim=(1, 2))

obj = (
    energy.mean(dim=-1)                # 1. 에너지 중력 (해발고도↓ 오아시스 바닥으로!)
    + 0.50 * comp.mean(dim=-1)         # 2. 군살 차단 주황 방벽 (bloat_weight = 0.50)
    + 0.25 * unc.mean(dim=-1)          # 3. 독안개 회피 바람 (unc_weight = 0.25)
    + 0.35 * repulsion                 # 4. N극 자석 반발력 (diversity_weight = 0.35)
).sum()
```

1. **힘 ①: 에메랄드 계곡으로 떨어지는 만유인력 (`1.0 * energy`)**:
   - 대원 발밑 현무암 경사면의 기울기(`d(energy)/d(delta)`)를 계산해서 **무조건 땅이 제일 깊게 파인 에메랄드 물웅덩이 바닥으로 쏜살같이 미끄러져 내려가!**
2. **힘 ②: 능선마다 솟아 대원을 밀어내는 주황색 에너지 방벽 (`+0.50 * pred_complexity`)**:
   - 그림 봐봐! 바위가 덕지덕지 복잡한 능선 위로 올라가려 하면 **주황색 반투명 에너지 장벽**이 팍 솟아서 대원을 밀어내고 있지?
   - 만약 어떤 대원이 *"기능 3개만 더 붙이면 점수 높겠지?"* 하고 헛발질을 하면, **`0.50 * comp` 가 거대한 벽을 세워서 "닥치고 군살 빼는 내리막길로만 굴러!!"** 하고 물리적으로 가로막아 버리는 거야!
3. **힘 ③: 늪지대 가장자리에서 뿜어져 나오는 보라색 독안개 역풍 (`+0.25 * std`)**:
   - 데이터 근거가 얇은 독안개 늪 쪽으로 발을 내디디면 `unc` 가 높아지며 바깥으로 밀려나, 철저하게 **실데이터로 검증된 단단한 지반**으로만 수렴해!
4. **힘 ④: 두 대원이 부딪치자 파란 스파크를 튀기며 튕겨내는 N극-N극 자석 반발력 (`+0.35 * relu(sim - 0.35)^2`)**:
   - **솔직히 이 모델 설계에서 제일 미친 아이디어가 바로 이거야!!**
   - 일반 최적화 알고리즘으로 8명을 그냥 굴리면 어떻게 돼? **8명 전부 다 제일 깊은 계곡 1곳 바닥에 우르르 몰려가서 팔짱 끼고 겹쳐 앉아 버려!(Mode Collapse!)**
   - 근데 우리 코드는 8명 허리에 같은 N극 자석을 차게 해 놨어! 두 대원의 전략 방향 코사인 유사도 `sim` 이 **`0.35` 임계치를 넘어서 가까워지자마자**, 그림 속처럼 **두 대원 사이에서 시퍼런 전기 초승달 충격파가 팍!! 터지면서 서로 정반대 계곡으로 날려 버려!!**

```text
================================================================================
   [컷 #5 전술 레이더 — N극 자석 반발력이 만드는 '4개 독립 오아시스' 점령 작전]
================================================================================

  (자석 없을 때: Mode Collapse)          (CRUX N극 자석 + 0.35 반발력 ON!)

          [계곡 #1]                             [계곡 #1] ◀🚩대원1 (입력 0번 자동화)
       🤖🤖🤖🤖🤖🤖🤖🤖                        /         \
       (8명 전부 한 곳 겹침)           ⚡파란 충격파!   ⚡파란 충격파!
       (유저: "다 똑같은 소리네 ㅉ")          /               \
                                   [계곡 #2] 🚩대원2       🚩대원4 [계곡 #4]
          [계곡 #2]    (텅 빔)     (죄책감UI 삭제)         (기존 툴 플러그인화)
          [계곡 #3]    (텅 빔)                     ⚡파란 충격파!
          [계곡 #4]    (텅 빔)                             \
                                                   [계곡 #3] 🚩대원3 (주간 총량제)
================================================================================
```

5. **구면 이탈 방지 & 최정예 Top-4 깃발 선발 + Stage 3 조종사 진화**:
   - 매 스텝 구르고 튕겨 나간 뒤에도 항상 **`RMS == 1.0` 구면 위로 재사영**해서 지형 밖으로 튕겨 나가는 걸 막고,
   - 마지막엔 [`discover_pivots`](../crux_model/crux_model/models/crux_brain.py#L268-L297) 가 탐욕적 다양성 선발(`util = -energy - 0.35 * max_cosine_sim`)로 **에너지 제일 낮고 서로 방향이 가장 안 겹치는 4개의 물웅덩이에 황금 비콘 깃발(`#1 ~ #4`)** 을 꽂아!
   - 게다가 훈련 마지막 **Stage 3 (`3,000`스텝 Latent GRPO, `grpo_group_size: 6`)** 에서는 [`compute_crux_grpo_loss`](../crux_model/crux_model/losses/crux_losses.py#L227-L320) 가 월드헤드를 꽁꽁 얼려 둔 채(`reward_world`), **아예 컷 #4의 낙하산 조종사 자체한테 *"더 깊고, 더 가볍고, 더 안 겹치는 계곡을 찾아오는 놈한테 이점 가중치 몰빵!"* 하고 강화학습**을 돌려버려! 그래서 Stage 3까지 끝나면 조종사가 처음 14스텝 낙하부터 미친 듯이 오아시스로 꽂히게 돼!

---

## 제5막. 역사 홀로그램 지도 겹치기 & 저에고 통역사 쇠사슬 봉인

자, 여기까지 오면 진짜 핵심 질문 하나만 남아:
> **"와 4개 오아시스에 깃발 꽂는 물리 엔진 지리네!! 근데 그 깃발 4개는 사실 `[-0.18, +1.42, -0.77, ...]` 같은 512차원 숫자 좌표잖아? 그 숫자를 보고 사람이 무슨 행동인지 어떻게 알아들어?!"**

여기서 마지막 **역사 홀로그램 오버레이**와 **저에고 통역사 봉인**이 딱 맞아떨어지며 피날레를 장식해!

### 🎨 [컷 #6] 역사 홀로그램 오버레이 & 최종 증언 — `crux_history_overlay`

- **파일명**: `crux_history_overlay.png`
- **레퍼런스 연결(`ImagePaths`)**: `[crux_world_overview.png, crux_magnet_oases.png]` *(컷 #1 대륙 + 컷 #5 황금 깃발 4개 그대로 유지!)*
- **화면비(`AspectRatio`)**: `16:9`
- **복붙용 디퓨전 프롬프트**:
```text
In the exact same stylized Unreal Engine 5 3D strategy game art style and exact continent terrain as the reference images, sweeping elevated 3/4 isometric twilight view of the entire continent with a breathtaking semi-transparent holographic historical map layer hovering just above the 3D terrain. Around the glowing red pin on the crimson volcanic lava cliff, clusters of dim translucent crimson ghost-tombstone holograms float solemnly over the magma peak. Around each of the four tall golden beacon flags planted inside the deep emerald-turquoise canyon oases below, clusters of bright glowing golden star-crystal holograms sparkle and connect to the beacon flags via luminous golden tether beams. Cinematic stylized 3D game graphics, zero text, zero UI, zero letters.
```

### 👀 [컷 #6 그림 해부 — "용암 위의 붉은 유령 묘비들이랑, 황금 깃발 주변의 별빛 크리스탈들 보여?!"]

1. **용암 꼭대기 빨간 핀 주위에 떠다니는 붉은 반투명 유령 묘비 홀로그램들 — `similar_graveyard_warnings`**:
   - 학습 완료 후 **221만 개 실제 과거 데이터 전체**를 이 512차원 지형에 미리 찍어 [`PrecedentIndex`](../crux_model/crux_model/inference/retrieval.py#L24-L119) (`vectors.npz` + `metadata.jsonl`)에 저장해 놔.
   - 그리고 네 기획안 빨간 핀(`delta_cur`)이랑 기존 판(`z_board`)을 들고 **`0.70 * delta_sim + 0.30 * board_sim`** 가중 코사인 유사도로 `outcome_filter=0`(무덤행 실패작)만 검색해!
   - 그러면 대륙 위 홀로그램 지도에서 **네 빨간 핀 반경 10m 안에서 실제로 망했던 Steam 게임·Kickstarter·Google Play 앱 원문들**이 유령 묘비처럼 둥둥 떠올라 네 눈앞에 영수증처럼 들이밀어져! (*"니가 하려는 그 짓거리, 2022년·2024년에도 똑같이 해서 유저 97% 3일 만에 이탈하고 서버 닫았어!"*)
2. **4개의 황금 깃발마다 황금 빛줄기로 연결된 찬란한 황금 별 크리스탈들 — `matched_win_precedents`**:
   - 반대로 4명의 정찰대가 오아시스 바닥에 꽂은 각각의 피벗 좌표 `p_delta` 마다 **`outcome_filter=2`(실제 판을 깬 돌파 성공작)** 로 검색을 걸어!
   - 그러면 512차원 숫자 벡터였던 피벗 #1~#4가 **즉시 살과 피가 붙은 실제 역사적 승리 선례들의 구체적 메커니즘**으로 현상돼!
     - *"피벗 #1 오아시스 좌표(+39.4점p 상승)와 코사인 유사도 0.86으로 가장 가까운 실제 돌파 사례들: 입력창을 0개로 지우고 OS 캘린더 훅만 연결했던 X 유틸리티, 게임 내 피드백 지연을 0.05초로 줄여 10배 성장한 Y 작품..."*
3. **고정 JSON 처방전 & 에고 0% 통역사 쇠사슬 — [`CruxPrescription`](../crux_model/crux_model/inference/prescription.py#L61-L84) + [`AntiEgoTranslator`](../crux_model/crux_model/translator/raon_translator.py#L155-L224)**:
   - 이 모든 숫자(판정 등급, 에너지, 무덤/돌파 확률, 4축 성적표 ± `std`, Sparsemax 바이트 원문 스팬, 무덤 경고 선례, 4개 피벗 리프트 & 승리 선례)가 **일반 LLM이 단 1글자도 못 고치게 JSON 쇠사슬로 잠긴 채** 출력돼.
   - 마지막에 통역사 LLM(`KRAFTON/Raon-1-mini` with `reasoning_effort="none"` 또는 `Qwen/Qwen3.8-27B`)은 오직 저 JSON을 훈수 없이 깔끔한 한국어로 번역만 하고, 만약 통역사 주제에 자기 에고를 섞어서 숫자 하나라도 누락하거나 *"무조건 성공합니다"* 같은 헛소리를 붙이면? **[`verify_translation_fidelity`](../crux_model/crux_model/translator/raon_translator.py#L120-L152)** 가 즉시 그 출력을 폐기하고 100% 무오차 결정론적 리포트([`render_deterministic_report`](../crux_model/crux_model/translator/raon_translator.py#L45-L118))로 강제 롤백시켜 버려!

---

## 제5.5막. 실전 텐서 궤적 풀 트레이싱 — "내 한 문장이 53.93M 4대 장기를 관통해 4개 오아시스 깃발로 바뀌는 과정"

방금 우리가 4막·5막에서 본 화려한 3D 게임 세계가 실제 파이토치 텐서(`crux_t4_55m`, 총 **`53,927,753`개 파라미터**) 안에서는 어떤 크기의 행렬로 변신하며 흘러가는지 한 눈에 정리해 둘게! 놀랍게도 이 거대한 지형 엔진 전체 용량이 고작 **53.93M (약 5,400만 파라미터)** — 70B LLM의 **1/1,300** 크기야! 그런데도 왜 기획만큼은 70B LLM을 찢냐? **문장 생성(잡담)용 뇌세포를 1개도 안 두고, 4대 기획 전용 장기에 100% 몰빵했기 때문이야:**

| 장기 # | 모듈 클래스 | 정확 파라미터 수 (패치 후 실측) | 3D 게임 대륙 속 담당 배역 |
|---|---|---|---|
| **Organ 1** | [`DynamicByteSlotEncoder`](../crux_model/crux_model/models/byte_slot_encoder.py#L84-L215) | **`13,869,185`** (`25.7%`) | 생 UTF-8 바이트 해부 -> 정보 놀라움(`log(1+s_i)`) 측정 -> 공중 24+24 크리스탈 응축 |
| **Organ 2** | [`DynamicEquilibriumBrain`](../crux_model/crux_model/models/equilibrium_core.py#L175-L326) | **`13,346,104`** (`24.7%`) | `FiLM`+`LoRA`+`edge_bias` 실시간 지각변동 생성 -> 52노드 8스텝 균형 안착(`z_board`) |
| **Organ 3** | [`CruxEnergyWorldHead`](../crux_model/crux_model/models/energy_world_head.py#L33-L237) | **`11,654,352`** (`21.6%`) | 4대 바이옴 해발고도 계산 + `RMS=1.0` 구면 사영 + `sparsemax` 레이저 적출 + 유리돔 백신 |
| **Organ 4** | [`CruxFlowGenerator`](../crux_model/crux_model/models/flow_generator.py#L48-L253) | **`15,058,112`** (`27.9%`) | 구름 포털 -> `Rectified Flow` 직선 활강(`14`스텝 Heun + `CFG 2.0`) -> 4대 물리 가이던스 조종사 |
| **합계** | [`CruxBrain`](../crux_model/crux_model/models/crux_brain.py#L27-L323) | **`53,927,753`** (`100.0%`) | 단 하나의 비-LLM End-to-End 미분 가능 전략 지형 엔진! |

### 🔬 단 1회 추론(`diagnose_and_plan`) 동안 텐서 모양이 변하는 풀 트레이스

```text
  [입력] baseline_text (최대 640 UTF-8 바이트) + proposal_text (최대 1,280 UTF-8 바이트)
     │
     ▼  (Organ 1: DynamicByteSlotEncoder)
  byte_emb + role_emb ──▶ [1, 640, 256] & [1, 1280, 256]
     │  └─▶ byte_surprise [1, L]  ──▶  w_byte2slot [1, 24, L] (역추적 케이블 저장!)
     ▼
  board_slots [1, 24, 512]  &  prop_slots [1, 24, 512]   ◀ 컷 #2 파란/은빛 크리스탈 24+24개!
     │
     ▼  (Organ 2: DynamicEquilibriumBrain)
  h0 = [board_slots(24), prop_slots(24), meta_tokens(4)] ──▶ [1, 52, 512]
     │  ├─▶ hyper_ctrl: gammas/betas + Q/V LoRA(rank=8) + edge_bias [1, 8, 52, 52]
     │  └─▶ 8스텝 균형 루프 + ponder gate ──▶ h_eq [1, 52, 512], z_board [1, 512]
     ▼
  (Organ 3: CruxEnergyWorldHead)
     │  ├─▶ sparsemax 3종 [1, 24] x w_byte2slot ──▶ 원문 병목/급소/군살 UTF-8 바이트 스팬 적출!
     │  ├─▶ delta_raw ──▶ torch.rsqrt 구면 사영 ──▶ delta_cur [1, 512] (정확히 RMS == 1.0!)
     │  └─▶ evaluate_intervention(z_board, delta_cur) ──▶ energy, preds [1, 4], std [1, 4], comp
     ▼
  (Organ 4: CruxFlowGenerator + discover_pivots)
     │  ├─▶ 랜덤 구름 x0 ~ N(0, I) [1, 8, 512]  (정찰대 8명 투하!)
     │  ├─▶ Heun 14스텝 ODE + CFG 2.0 ──▶ 오아시스 상공 착지 [1, 8, 512]
     │  ├─▶ 6스텝 4대 물리 가이던스(에너지+복잡도벽+불확실성+N극자석0.35) + 매 스텝 RMS=1.0 재사영
     │  └─▶ 탐욕적 다양성 선발 ──▶ 최정예 Top-4 깃발 pivot_deltas [1, 4, 512] + 리프트 점수
     ▼
  (PrecedentIndex 코사인 검색 -> JSON CruxPrescription 봉인 -> AntiEgoTranslator 출력!)
```

봐봐! **단 한 군데도 "다음 글자 확률"을 굴리는 곳이 없어!**
오직 **[바이트 놀라움 압착 -> 동적 지각변동 균형 -> 구면 고정 해발고도 + Sparsemax 외과 적출 -> 직선 플로우 활강 + 4대 물리 자석 탐색 -> 221만 역사 홀로그램 매칭]** 으로 끝장을 보고, **인간 언어는 맨 마지막 0.1% 단계에서만 쇠사슬 채운 통역사한테 출력 번역만 시키는 구조**야.

---

## 제6막. 36,000스텝 3단계 진화 로드맵 — "Colab T4 위에서 이 대륙이 조각되는 전체 과정"

지금 Colab T4 위에서 돌고 있는 [`crux_t4_55m.yaml`](../crux_model/configs/crux_t4_55m.yaml#L51-L86) 풀 학습 파이프라인은 이 거대한 3D 대륙을 **한 번에 대충 빚는 게 아니라, 3번에 걸친 지각 조각 공정**으로 깎아 내! (앞에 2,000만 원짜리 H100 안 쓰고도, `grad_checkpointing: true` + `item 32 / twin 16 x accum 2` 배치 튜닝 덕분에 VRAM `7,147 MiB` 로 넉넉하게 순항 중이지!)

```mermaid
flowchart LR
    S1["Stage 1 (25,000 steps): Joint Pretrain - Base Terrain + Rectified Flow"] --> S2["Stage 2 (8,000 steps): Hard Twins 2.0x + 100% Hype Glass Dome"]
    S2 --> S3["Stage 3 (3,000 steps): Freeze World -> GRPO Scout Pilot RL"]
    S3 --> IDX["Build 2.21M PrecedentIndex + Final Test Evaluation"]
```

### 🏔️ 단계별 대륙 변화표

| 단계 | 스텝 / 학습률 | 지형 위에서 벌어지는 일 | 검증 관문 (`eval_interval`) |
|---|---|---|---|
| **Stage 1: 기초 지각 형성** | **`25,000` 스텝** (`lr=3.5e-4`, 워밍업 1,000) | 221만 개 전체 실데이터로 4대 바이옴 높낮이(`reg` + `focal`)를 잡고, 절반 확률(`0.5`)로 핑크 꽃가루 방풍 훈련을 하며, 낙하산 조종사(`flow`)가 8개 계곡 직선 항로를 처음 배움 | 매 `500`스텝마다 `val_stage1_latest.md` + 7대 기둥 채점 |
| **Stage 2: 초정밀 절벽 연마** | **`8,000` 스텝** (`lr=1.2e-4`, 워밍업 300) | **`twin_min_surface_sim: 0.35` + 쌍둥이 가중치 2배(`2.0x`)** 로 닮은꼴 하드 트윈만 데려와 공개처형! **허세 꽃가루 백신 100%(`hype_aug_prob: 1.0`, penalty `2.0x`)** 로 유리돔 강화! 무덤 오탐 페널티 `1.6x` 상향! | 매 `400`스텝마다 `Hard Twins` & `Hype Abs Drift` 집중 심사 |
| **Stage 3: 정찰대 강화학습 (`GRPO`)** | **`3,000` 스텝** (`lr=5.0e-5`, 그룹 `6`명) | 월드헤드(`CruxEnergyWorldHead`)는 꽁꽁 얼려 놓고, 컷 #4 낙하산 조종사(`CruxFlowGenerator`)만 깨워서 **"너희끼리 안 겹치고, 복잡도 제일 낮고, 에너지 제일 깊은 오아시스 찍고 온 놈한테 상금 몰빵!"** | 매 `200`스텝마다 `Latent Planner Lift` & `Diversity` 급등 검증 |
| **최종 피날레** | 학습 종료 즉시 | Test셋 `201,005`건 전수 평가(`test_report.json/.md`) + 전체 역사 벡터 인덱스(`retrieval_index`) 구축 + `GOAL_FINISHED`! | 최종 `ckpt_final.pt` + 영구 보관 |

> [!TIP]
> **6장 이미지 뽑고 나서 직접 확인하는 1분 자가 검수 치트키!**
> 네가 외부 디퓨전 모델(Nano Banana / Flux / GPT Image / Midjourney 등)에 아래 부록 프롬프트를 돌린 뒤 결과물이 제대로 나왔는지 아래 5가지만 훑어보면 돼:
> 1. **색상 일치**: 모든 컷에서 화산 = **진홍/주황**, 사막 = **베이지**, 늪지 = **보라 안개**, 오아시스 = **에메랄드/청록 물웅덩이**로 일관되는가? (만약 딴 세상으로 튐 -> Cut #1 레퍼런스 가중치를 올리자!)
> 2. **글자 제로**: 이미지 안에 AI가 마음대로 써넣은 깨진 영어/한글 찌꺼기 텍스트가 1글자라도 들어가면 감점! (Cut #1~#6 전부 `zero text, zero UI, zero letters` 가 들어가 있음!)
> 3. **대원 숫자 & 직선 궤적 (Cut #4~#5)**: 8개의 아이보리-골드 정찰대가 4개의 서로 다른 에메랄드 물웅덩이(황금 깃발 4개)로 나뉘어 꽂히는 게 한눈에 보이는가?
> 4. **방풍 유리돔 vs 꽃가루 (Cut #3)**: 빨간 핀 주변 반투명 유리돔 바깥에서 분홍·금색 꽃가루가 부딪혀 튕기는가?
> 5. **전기 충격파 (Cut #5)**: 주황 에너지 벽과는 별개로, 가까이 붙은 두 대원 사이에 **시퍼런 전기 초승달 스파크**가 터지고 있는가?

---

## 에필로그. 한눈에 끝내는 일반 LLM vs CRUX 3D 지형 엔진 최종 비교표

| 비교 항목 | 일반 LLM (`ChatGPT · Claude · Gemini`) | 우리 `급소 (CRUX)` 3D 지형 엔진 |
|---|---|---|
| **뇌 속 작업 공간** | 1차원 텍스트 외줄 (`다음 토큰 확률` 이어 붙이기) | 매 판마다 하이퍼네트워크로 새로 조각되는 **512차원 연속 3D 에너지 지형** |
| **지형 깎는 데이터** | 15초짜리 RLHF 아첨 따봉 + 인터넷 설렁설렁 텍스트 평균 | **9개 도메인 · 17개 실데이터 221만+건**의 실제 `생존 · 파괴 · 군살제거 효율` |
| **사고 깊이** | 1패스로 주절주절(또는 말로 자기합리화 CoT) | 52개 노드(판24+제안24+메타4)가 **최대 8스텝 균형 안착(`DynamicEquilibriumBrain`)** |
| **허세 단어("초개인화")** | 감동받아 점수 올려주고 기능 2개 더 붙여줌 | **유리돔 백신(`compute_hype`)** 으로 바람 전부 튕겨내고 점수 `0.3 pts` 이내 철벽 방어 |
| **군살·병목 진단** | 뜬구름 일반론 (*"UX를 개선하세요"*) | **`sparsemax` 레이저** 로 0.000 칼절삭 후 원문 UTF-8 바이트 구간 정확 적출 |
| **대안 제시 방식** | 컨셉 짬뽕 (`시간 포식자`, `보이지 않는 설계`) 1개 툭 던짐 | **8명 낙하산(`Rectified Flow` + `Heun 14` + `CFG 2.0`)** 투하 후 **`[에너지 + 군살방벽 + 독안개 + N극 자석 0.35]`** 로 굴려 **서로 안 겹치는 4개 오아시스** 점령 |
| **근거 증명** | *"성공할 가능성이 있습니다"* (근거 없음) | 221만 건 **역사 홀로그램 오버레이(`PrecedentIndex`)** 로 붉은 무덤 선례 & 황금 승리 선례 원문 직접 제시 |
| **통역사 통제** | 지가 기획하고 지가 아첨하고 지가 헛소리 | JSON(`CruxPrescription`) 쇠사슬 봉인 + **이탈 감지 시 자동 롤백(`verify_translation_fidelity`)** |

---

## 📚 [부록] 전체 6장 3D 게임 스타일 레퍼런스 체인 & 복붙용 디퓨전 프롬프트 레시피

아래 6장을 **위에서 아래 순서대로, 지정된 레퍼런스 이미지를 첨부해서** 돌리면 6장 전부 완벽히 같은 언리얼 엔진 5 전략 게임 세계관·색감·아이소메트릭 시점으로 통일된 화보집이 완성돼! (모두 **화면비 `16:9`**, **텍스트·UI 삽입 금지**)

| 순서 | 이미지 이름 (`ImageName`) | 레퍼런스 첨부 (`ImagePaths` 체인) | 핵심 역할 & 체크할 픽셀 포인트 |
|---|---|---|---|
| **#1** | `crux_world_overview` | *(없음 — 마스터 앵커)* | 4대 바이옴(좌상단 용암산 · 중앙 사막 · 우상단 보라 늪지 · 하단 에메랄드 4협곡) 전체 구도 확정 |
| **#2** | `crux_continent_uplift` | `#1 (crux_world_overview)` | 공중 파랑 24 + 은색 24 크리스탈, 중앙 황금 나침반 4개, 황금 거미줄 중력선, 지각 충격파 |
| **#3** | `crux_lava_surgery` | `#1 (crux_world_overview)` | 용암산 꼭대기 빨간 핀 + 투명 유리돔, 튕겨 나가는 핑크·골드 꽃가루, 빨강/초록 레이저 빔 |
| **#4** | `crux_parachute_drop` | `#1` + `#3` | 구름 포털 -> 황금-청록 육각 낙하산 대원 8명 + 팽팽한 직선 황금 기류 리본 |
| **#5** | `crux_magnet_oases` | `#1` + `#4` | 주황색 군살 방벽 + 보라 안개 밀어냄 + **두 대원 사이 파란 전기 자석 충격파** -> 4개 협곡 황금 깃발 |
| **#6** | `crux_history_overlay` | `#1` + `#5` | 용암 위 붉은 유령 묘비 홀로그램 무리 + 4개 황금 깃발에 황금 빛줄기로 이어진 별 크리스탈 무리 |

### 📋 1~6번 영문 프롬프트 전체 복붙 모음 (한 번에 긁어가기용)

#### Cut #1 — `crux_world_overview` (Ref: None)
```text
Stylized 3D strategy adventure video game world diorama rendered in Unreal Engine 5, elevated 3/4 isometric aerial camera overlooking a vast dramatic floating island continent with four distinct color-coded elevation biomes. Upper-left: jagged towering volcanic obsidian mountain peaks with glowing molten crimson-orange lava cliffs rising high into the sky. Center: a wide, flat, monotonous dusty beige sandstone desert plateau. Upper-right: a low shadowy marshland shrouded in swirling translucent toxic purple-violet miasma fog over cracked dark mud. Lower foreground and scattered deep valleys: four deep sunken emerald-turquoise crystal canyon oases with sheer dark basalt walls and radiant glowing cyan-teal spring water pools at the lowest elevation. Dramatic golden-hour rim lighting, volumetric mist, rich stylized 3D game graphics, ultra-crisp diorama detail, zero text, zero UI, zero letters, zero frames.
```

#### Cut #2 — `crux_continent_uplift` (Ref: Cut #1)
```text
In the exact same stylized Unreal Engine 5 3D strategy game art style, lighting, and biome color palette as the reference image, depict the live tectonic creation of the 3D energy continent from raw glowing wireframe bedrock. In the upper air above the rising terrain, clusters of 24 translucent slate-blue crystal prisms on the left and 24 silver-white crystal prisms on the right orbit around four radiant golden floating compass monoliths at the center, linked by glowing golden spiderweb gravity filaments. Golden tectonic shockwave lines ripple through the ground as crimson lava cliffs push upward on the left and deep glowing emerald-turquoise canyons carve downward on the right. Elevated 3/4 isometric game camera, crisp 3D game graphics, zero text, zero UI, zero letters.
```

#### Cut #3 — `crux_lava_surgery` (Ref: Cut #1)
```text
In the exact same stylized Unreal Engine 5 3D strategy game art style and volcanic obsidian cliff aesthetic as the reference image, show a dramatic mid-close 3/4 isometric view of the jagged crimson-orange volcanic lava cliff summit. Stuck precariously on the molten peak is a single glowing red tactical beacon pin surrounded by a shimmering transparent glass energy dome shield; colorful glittery pink-gold confetti wind gusts slam against the glass dome and bounce harmlessly off without moving the pin. From above, three razor-sharp luminous laser scanner beams shine down onto the cliff: red scanner beams highlight heavy, bloated glowing molten boulders clinging to the rock face, while one thin emerald-green laser beam traces a narrow glowing fracture running down toward a massive stone dam blocking a dry gorge below. Crisp 3D video game graphics, zero text, zero UI, zero letters.
```

#### Cut #4 — `crux_parachute_drop` (Ref: Cut #1 + Cut #3)
```text
In the exact same stylized Unreal Engine 5 3D strategy game art style and exact island continent layout as the first reference image, elevated high-angle 3/4 isometric aerial view. High in the twilight sky, a luminous swirling white cloud portal releases eight sleek ivory-and-gold tactical scout drones descending beneath glowing translucent golden-cyan hexagonal light-parachutes. Behind each of the eight descending scouts stretch crisp, taut, straight glowing golden-white airflow ribbons (rectified straight flight trajectories) banking decisively away from the crimson volcanic mountain and flat beige desert plateau, steering straight down toward the deep glowing emerald-turquoise canyon oases below. Dramatic volumetric god rays, crisp 3D game graphics, zero text, zero UI, zero letters.
```

#### Cut #5 — `crux_magnet_oases` (Ref: Cut #1 + Cut #4)
```text
In the exact same stylized Unreal Engine 5 3D strategy game art style, emerald canyon basins, and ivory-gold scout design as the reference images, dynamic mid-close 3/4 isometric tactical view across the network of deep sunken emerald-turquoise canyons. Eight glowing ivory-gold tactical scouts glide down steep rocky slopes leaving radiant cyan trajectory trails. Translucent glowing orange vertical energy barrier walls rise along cluttered jagged ridges pushing scouts away; swirling toxic purple mist pushes them out of the marsh edge. Crucially, where two scouts veer close together, vivid crackling electric-blue crescent magnetic repulsion shockwave arcs burst between them, flinging them apart into four completely separate deep emerald canyon basins, where four tall radiant golden beacon flags stand planted in the glowing turquoise water pools. Crisp 3D game graphics, zero text, zero UI, zero letters.
```

#### Cut #6 — `crux_history_overlay` (Ref: Cut #1 + Cut #5)
```text
In the exact same stylized Unreal Engine 5 3D strategy game art style and exact continent terrain as the reference images, sweeping elevated 3/4 isometric twilight view of the entire continent with a breathtaking semi-transparent holographic historical map layer hovering just above the 3D terrain. Around the glowing red pin on the crimson volcanic lava cliff, clusters of dim translucent crimson ghost-tombstone holograms float solemnly over the magma peak. Around each of the four tall golden beacon flags planted inside the deep emerald-turquoise canyon oases below, clusters of bright glowing golden star-crystal holograms sparkle and connect to the beacon flags via luminous golden tether beams. Cinematic stylized 3D game graphics, zero text, zero UI, zero letters.
```
