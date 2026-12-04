# `급소 (CRUX)` 전 분야 통합 기획 학습 데이터셋

LLM 없이 **기존 판을 읽고 급소 한 방(뺄셈·비틀기)을 찌르는 단독 기획 특화 모델** 전용 실전 학습·검증·대조 데이터셋.

## 핵심 설계 원칙
1. **LLM 개입 0%**: 수집, 정제, 기존 판 이웃 탐색, 뺄셈/추가 구조 추출, 성적표 계산, 대조 쌍 매칭 전 과정에서 LLM/GPT를 단 한 줄도 사용하지 않음.
2. **분야 하드코딩 0%**: 모델 학습 입력에는 `domain`/`source` 이름표를 노출하지 않음 (감사용 `_audit_*` 컬럼만 파일 끝부분에 별도 격리). 모든 분야를 동일한 3칸 규격(`[기존 판]` + `[실제로 가한 변화]` → `[3대 현실 성적표]`)으로 통일.
3. **실패·무덤 70~75% 보존**: 성공한 놈만 남는 생존자 편향을 깨기 위해 탈락·포기·0다운로드·0플레이·0인용·펀딩실패·비인기 무덤 데이터를 70~75% 비중으로 정밀 배치.
4. **5대 지뢰밭 방어 완료**:
   - 무덤 잘림(생존자 편향) 제거
   - 체급 맞추기 (`peer_tier`: 규모·예산·연도·퍼블리셔 크기별 백분위 환산)
   - 파손 연도/미결정 대기 상태 자동 제외
   - 사후 수상/다운로드 자랑질 정화 + 미래 이웃 누수 0% (`neighbor_unix <= target_unix`)
   - LLM 합성 데이터 오염 0%

## 최종 출력물 (`/home/antigravity/crux_data/final/`)
- `crux_items_{train,val,test}.parquet`: 7대 분야 전수 통합 단건 데이터
- `crux_twins_{train,val,test}.parquet`: 겉보기는 비슷한데 천국과 지옥으로 갈린 '쌍둥이 공개 처형' 대결 쌍 데이터
- `crux_dataloader.py`: 비-LLM UTF-8 바이트 인코더 + 3채널 구조 차분 해시백 탑재 PyTorch `DataLoader`
- `dataset_card.json` & `audit_report.md`: 전수 검증 통계 및 지뢰밭 감사 리포트

## 실행 순서
```bash
/home/antigravity/crux_data/.venv/bin/python scripts/01_download_core.py
/home/antigravity/crux_data/.venv/bin/python scripts/02_parse_research.py
/home/antigravity/crux_data/.venv/bin/python scripts/03_parse_patents.py
/home/antigravity/crux_data/.venv/bin/python scripts/04_parse_startups_apps.py
/home/antigravity/crux_data/.venv/bin/python scripts/05_parse_games.py
/home/antigravity/crux_data/.venv/bin/python scripts/06_parse_software.py
/home/antigravity/crux_data/.venv/bin/python scripts/07_parse_content_everyday.py
/home/antigravity/crux_data/.venv/bin/python scripts/08_build_baseline_and_diff.py
/home/antigravity/crux_data/.venv/bin/python scripts/09_build_unified_crux.py
/home/antigravity/crux_data/.venv/bin/python scripts/10_build_contrastive_twins.py
/home/antigravity/crux_data/.venv/bin/python scripts/11_verify_and_audit.py
```
