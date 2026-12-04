# `급소 (CRUX)` 전 분야 통합 학습 데이터셋 최종 검증 리포트
- **전체 단건 학습 데이터**: **2,618,767건** (실패/무덤 비율 **70.12%**)
- **'쌍둥이 공개 처형' 대결 쌍 데이터**: **387,717쌍**
- **LLM 개입 여부**: **0% (전 코드 스캔 통과)**
- **시간 누수 / 스플릿 누수 / 분야명 노출**: **0건**

## 스플릿별 규격 및 규모
- `items_train`: {'rows': 2219431, 'size_mb': 946.02, 'fail_count': 1535222, 'fail_ratio': 0.6917, 'mid_count': 290968, 'win_count': 393241, 'controlled_count': 164760}
- `items_val`: {'rows': 198331, 'size_mb': 66.71, 'fail_count': 150311, 'fail_ratio': 0.7579, 'mid_count': 17703, 'win_count': 30317, 'controlled_count': 17037}
- `items_test`: {'rows': 201005, 'size_mb': 68.1, 'fail_count': 150840, 'fail_ratio': 0.7504, 'mid_count': 20201, 'win_count': 29964, 'controlled_count': 19705}
- `twins_train`: {'rows': 341469, 'size_mb': 122.65, 'mean_surface_similarity': 0.358, 'mean_score_gap': 66.49}
- `twins_val`: {'rows': 23087, 'size_mb': 8.83, 'mean_surface_similarity': 0.3543, 'mean_score_gap': 65.89}
- `twins_test`: {'rows': 23161, 'size_mb': 8.85, 'mean_surface_similarity': 0.3492, 'mean_score_gap': 66.38}

## 7대 분야·전 소스 실제 수량
- `github_40m` (software): **424,804건** (실패 76.2%, 승리 61,662건)
- `openalex_s3` (research): **368,052건** (실패 73.5%, 승리 58,107건)
- `hacker_news` (startup): **263,844건** (실패 74.1%, 승리 37,947건)
- `kickstarter` (startup): **255,934건** (실패 54.0%, 승리 79,026건)
- `google_play_full` (apps): **222,664건** (실패 79.7%, 승리 32,432건)
- `tmdb_movies` (content): **206,199건** (실패 78.9%, 승리 16,103건)
- `food_com` (everyday_cooking): **187,176건** (실패 77.9%, 승리 28,037건)
- `uspto_patents` (patent): **146,342건** (실패 67.3%, 승리 21,803건)
- `steam_games` (game): **114,783건** (실패 61.1%, 승리 24,046건)
- `upworthy_rct` (content): **100,191건** (실패 72.5%, 승리 17,719건)
- `reddit_geclm` (community_ideas): **99,436건** (실패 69.7%, 승리 23,517건)
- `google_play_2026` (apps): **96,152건** (실패 51.1%, 승리 20,995건)
- `openreview_papers` (research): **48,731건** (실패 46.7%, 승리 15,891건)
- `global_game_jam` (game): **26,232건** (실패 28.5%, 승리 5,617건)
- `boardgamegeek` (game): **22,009건** (실패 89.2%, 승리 2,201건)
- `product_hunt` (startup): **21,739건** (실패 37.8%, 승리 4,506건)
- `mobilerec` (apps): **10,140건** (실패 37.4%, 승리 2,498건)
- `openreview_nhop` (research): **4,339건** (실패 31.8%, 승리 1,415건)
