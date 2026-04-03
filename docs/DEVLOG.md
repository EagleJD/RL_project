# DEVLOG.md — 개발 일지

네트워크 보안 Self-Play RL 프로젝트 구현 과정 기록.

---

## [docs/THEORY.md] — 이론 정리 문서 초기 작성

### 1. 무엇을 구현했는가
- POSG 정의 및 구성요소 (7-튜플 수식 포함)
- Q-learning Bellman 업데이트 규칙 (LaTeX 수식)
- Epsilon-greedy 탐색-활용 트레이드오프 및 감쇠 스케줄 수식
- Self-play 원리와 Nash Equilibrium 수렴 직관
- 부분 관측(partial observability)이 게임에 미치는 영향
- 제로섬 게임과 minimax 개념
- 보상 함수 설계 원칙

### 2. 왜 이렇게 설계했는가
이론 문서를 코드 구현 전에 작성하는 이유: 
- 각 설계 결정(보상 크기, 상태 인코딩 등)의 이론적 근거를 미리 명확히 함
- 이후 코드를 볼 때 "왜 이렇게 했는가"를 빠르게 참조할 수 있음

### 3. 구현 중 마주친 문제와 해결
- 이 프로젝트의 보상 구조가 완전한 제로섬이 아님을 발견:
  허니팟 이벤트에서 공격자 -5, 방어자 +8로 합이 +3
  → DECISIONS.md에 이를 의도적 설계 결정으로 기록

---

## [environment.py] — 그리드 환경 구현

### 1. 무엇을 구현했는가
- `NetworkSecurityEnv` 클래스: 4×4 그리드 기반 2인 게임 환경
- 노드 타입 상수: EMPTY, SERVER, HONEYPOT, TARGET, ENTRY
- `reset()`: 공격자를 진입점에, 허니팟 2개를 랜덤 유효 위치에 배치
- `get_attacker_state()`: 공격자 부분 관측 상태 (위치 인덱스 0~15)
- `get_defender_state()`: 방어자 완전 관측 상태 (3-튜플 정수 인코딩, 0~4095)
- `step(attacker_action, defender_action)`: 방어자→공격자 순 행동 적용 + 보상 계산
- `render()`: 공격자/방어자 시점 병렬 텍스트 출력
- `get_grid_array()`: matplotlib 히트맵용 numpy 배열 반환

### 2. 왜 이렇게 설계했는가

**방어자 행동 먼저 처리하는 이유:**
방어자가 공격자의 다음 이동을 "예측"해 허니팟을 미리 이동시키는 전략을 학습할 수 있도록.
만약 공격자가 먼저 이동하면 방어자는 항상 반응적(reactive)이 되어 게임이 단조로워짐.

**상태 인코딩 방식:**
방어자 상태 = `a_idx * 256 + h1_idx * 16 + h2_idx`
- 단순 혼합 인코딩 (mixed-radix encoding)
- 최대 4095로 배열 인덱싱 바로 가능, 별도 해시 테이블 불필요
- 공격자 상태 = 위치 인덱스 0~15 (16개)

**frozenset 사용 이유:**
서버 위치와 허니팟 위치 조회에 `in` 연산자를 사용하는데,
`frozenset`은 O(1) 조회 + 불변 → 실수로 서버 위치를 수정하는 버그 방지

### 3. 구현 중 마주친 문제와 해결

**문제:** 허니팟이 유효하지 않은 위치(서버, 목표, 진입점)에 배치될 수 있음
**해결:** `_compute_valid_positions()`로 허니팟 배치 가능 위치를 사전 계산,
reset()에서 이 리스트만 참조

**문제:** 두 허니팟이 같은 위치에 겹칠 수 있음
**해결:** `_apply_defender_action()`에서 다른 허니팟의 현재 위치를 비교하여 겹침 방지

**문제:** 공격자가 벽에 부딪혔을 때의 처리
**결정:** 이동 불가 → 현재 위치 유지 (reward는 정상 계산)
이로써 공격자가 "벽에 부딪히는" 행동을 반복하면 시간 패널티 -0.1이 누적되어 학습상 비효율적임을 깨닫게 됨

---

## [agent.py] — Q-Learning 에이전트 구현

### 1. 무엇을 구현했는가
- `QLearningAgent` 클래스
- Q-테이블: `np.zeros((state_size, action_size))` — 0 초기화
- `get_action(state, greedy)`: epsilon-greedy 행동 선택 (동점 tie-breaking 포함)
- `update(state, action, reward, next_state, done)`: Bellman TD 업데이트
- `decay_epsilon(decay_rate)`: 지수 감쇠
- `get_value(state)`, `get_policy(state)`: 조회 메서드
- `save()` / `load()`: numpy .npy 파일 I/O

### 2. 왜 이렇게 설계했는가

**Tie-breaking 무작위화 이유:**
Q값이 모두 0인 초기 상태에서 항상 action=0을 선택하면
특정 방향만 탐색되는 편향이 발생. `np.where(q_vals == max_q)`로 최고 Q값 행동들 중
랜덤 선택 → 초기 탐색 다양성 확보

**greedy 파라미터 이유:**
train.py에서 학습 중에는 greedy=False (epsilon 적용),
학습 후 시연/평가에는 greedy=True로 최적 정책만 실행 가능

**Q 0 초기화 (optimistic vs pessimistic 초기화 미사용):**
0 초기화는 중립적. Optimistic 초기화(+큰 값)는 탐색을 장려하지만
이 프로젝트는 epsilon이 1.0에서 시작하므로 초기 탐색이 이미 충분히 보장됨

### 3. 구현 중 마주친 문제와 해결
- 공격자 Q-테이블(16×4=64)과 방어자 Q-테이블(4096×9=36,864)의 크기 차이가 큼
  → 동일한 클래스로 state_size/action_size 파라미터만 다르게 인스턴스화
  → 코드 중복 없이 두 에이전트 관리 가능

---

## [train.py] — Self-Play 학습 루프 구현

### 1. 무엇을 구현했는가
- `compute_epsilon_decay()`: 정확한 감쇠율 계산 함수
- 메인 학습 루프: 10,000 에피소드 × 최대 50 스텝
- 두 에이전트 동시 Q-table 업데이트 (self-play)
- 에피소드 결과 분류: TARGET 도달 / 허니팟 걸림 / 타임아웃
- 주기적 콘솔 로그 (1,000 에피소드마다)
- `results/` 폴더에 학습 데이터(.npy) + 시각화(.png) 자동 저장

### 2. 왜 이렇게 설계했는가

**두 에이전트 동시 업데이트 (self-play 핵심):**
매 스텝에서 공격자, 방어자 순서로 모두 업데이트.
한 에이전트만 학습시키고 상대를 고정하면 일반 single-agent RL과 다를 바 없음.
동시 업데이트로 인해 환경이 비정상적(non-stationary)이 되어 수렴이 느리지만,
두 에이전트가 상호 적응하는 진정한 self-play 효과 발생.

**LOG_INTERVAL=1000 선택:**
10,000 에피소드 × 50 스텝 = 최대 500,000 스텝.
너무 자주 출력하면 I/O 병목, 너무 드물면 진행 상황 파악 어려움.
1000 에피소드마다 10번 출력으로 균형.

**에피소드 결과 분류 추적 이유:**
보상 수치만으로는 "공격자가 타임아웃으로 지는지 vs 허니팟에 걸려 지는지"
구분이 어려움. 결과 분류를 로그에 표시해 학습 질적 변화 모니터링 가능.

### 3. 구현 중 마주친 문제와 해결

**문제:** Epsilon 감쇠를 step 단위 vs episode 단위로 할지 결정
**해결:** episode 단위로 선택. 이유:
- 에피소드 길이가 가변적(1~50 스텝)이어서 step 단위면 짧은 에피소드가 불리
- "10,000 에피소드 동안 1.0→0.05" 목표를 에피소드 기준으로 달성하는 것이 직관적

**문제:** np.random.seed(42) 위치
**해결:** 파일 최상단에서 모듈 임포트 직후 시드 고정.
환경 초기화나 에이전트 생성 전에 시드가 설정되어야 완전한 재현성 보장.

---

## [visualize.py] — 시각화 구현

### 1. 무엇을 구현했는가
- `smooth()`: mode='same' 이동 평균 (입력과 동일 길이 반환)
- `plot_reward_curves()`: 공격자·방어자 에피소드 보상 곡선 (2패널)
- `plot_attacker_value_heatmap()`: V(s) 히트맵 + 최적행동 화살표 (2패널)
- `plot_defender_strategy_heatmap()`: hp1·hp2 선호 위치 히트맵 (2패널)
- `plot_summary()`: 6패널 종합 대시보드
- `create_all_plots()`: 위 4개 함수를 순서대로 호출하는 진입점
- `_draw_grid_labels()`: 히트맵 셀 레이블 공통 헬퍼

### 2. 왜 이렇게 설계했는가

**matplotlib.use("Agg") 이유:**
GUI 없는 환경(서버, CI, 헤드리스 터미널)에서도 파일 저장 가능하도록.
Agg 백엔드는 화면 출력 없이 파일로만 저장.

**방어자 선호도 계산 방식:**
방어자 Q-테이블의 각 상태에서 max Q값을 hp1/hp2 위치 인덱스별로 집계 후 평균.
"이 허니팟 위치에서 방어자가 높은 보상을 기대하는 상태가 얼마나 많은가"를 시각화.

**mode='same' 컨볼루션 이유:**
mode='valid'는 출력 길이가 달라져 x축 정렬이 복잡해짐.
mode='same'은 입력과 동일 길이 반환 → 에피소드 인덱스와 1:1 대응.
단, 양 끝단에 edge artifact가 있음 (허용 가능한 트레이드오프).

### 3. 구현 중 마주친 문제와 해결

**문제:** 한글 폰트 플랫폼별 차이
**해결:** `platform.system()`으로 OS 감지 후 Malgun Gothic(Windows) /
AppleGothic(macOS) / DejaVu Sans(Linux) 자동 선택.
Linux에서는 한글이 깨질 수 있으나 별도 폰트 설치 없이 실행 가능.

**문제:** 방어자 선호도에서 서버/목표/진입점 위치도 히트맵에 포함
**해결:** `_draw_grid_labels()`에서 고정 셀(E/T/S)에 텍스트 오버레이.
히트맵 숫자는 계산되지만 S/T/E 레이블이 덮어씌워져 직관적 구분 가능.

---

## [web/index.html] — 단일 파일 웹 시각화 구현

### 1. 무엇을 구현했는가
- 순수 HTML + CSS + JavaScript (Chart.js CDN 1개만 사용)
- 4구역 레이아웃: 컨트롤 패널 / 게임 그리드(Canvas) / 학습 곡선(Chart.js) / 전략 히트맵(Canvas) / 통계 패널
- `Env` 클래스: Python `environment.py` 완전 재현 (동일 상태 인코딩, 보상 구조)
- `Agent` 클래스: Float64Array Q-테이블, epsilon-greedy, Bellman TD 업데이트
- 속도 슬라이더: 스텝 모드(sp≤2) / 배치 모드(sp>2) 자동 전환
- `setTimeout` 기반 비동기 학습 루프 (UI 멈춤 없음)
- 리플레이 기능: 학습 완료 후 greedy 정책으로 에피소드 재생 (무한 루프)
- 이론 아코디언: 4개 항목 (관찰 가이드 / Q-learning 수식 / 부분관측 / Self-Play & Nash Eq.)
- CSS Grid 2×2 반응형 레이아웃 (모바일에서 1열로 자동 전환)

### 2. 왜 이렇게 설계했는가

**setTimeout vs requestAnimationFrame:**
rAF는 60Hz 고정으로 배치 모드에서 속도 제한 발생.
`setTimeout(fn, 0)`은 브라우저 여유 시 최대한 빨리 호출 → 배치 모드에서 수백 에피소드/틱 가능.
절대 동기 무한 루프 없음 → 매 틱 후 브라우저에 제어권 반환.

**스텝/배치 모드 분리:**
- 스텝 모드 (sp≤2): `runOneStep()` → Canvas 렌더 → `setTimeout(delay)` → 각 스텝 시각 관찰
- 배치 모드 (sp>2): `runFullEp() × N` → 한 번 렌더 → `setTimeout(0)` → 학습 속도 최대화
속도 슬라이더 조작 시 다음 tick에서 모드 전환, 중간 에피소드 상태 자동 폐기.

**Chart.js EMA 전략:**
50 에피소드마다 한 데이터 포인트 추가 (최대 200점). 매 에피소드 업데이트 시 렌더링 병목 방지.
EMA α=0.02 → 유효 창 ≈ 50ep. Python의 window=200과 비슷한 시각적 스무딩.

**Float64Array Q-테이블:**
JS 일반 배열 대비 메모리 연속 저장, V8 엔진 최적화 가능. 방어자 ~295KB로 JS에서 무리 없음.

### 3. 구현 중 마주친 문제와 해결

**문제:** Canvas 내부 해상도와 CSS 표시 크기 불일치 (고DPI 디스플레이에서 흐릿함)
**해결:** `width="352" height="352"` 속성으로 픽셀 해상도 고정. CSS `max-width:100%`로 반응형만 처리.

**문제:** 리플레이 중 버튼 재클릭으로 중복 애니메이션 실행
**해결:** `replaying` 불리언 플래그로 중복 진입 방지.

**문제:** 배치 모드로 전환 시 반쯤 진행된 스텝 모드 에피소드 처리
**해결:** `tick()` 진입 시 `sp > 2 && stepSt` 확인 후 즉시 `stepSt = null` 폐기. 미완 에피소드는 통계 미반영.

**문제:** Q값이 0인 초기 히트맵에서 화살표가 의미 없음
**해결:** 화살표 opacity를 Q값 강도 비례로 설정 (`alpha = max(0.15, (maxQ+7)/17)`). 학습 진행에 따라 자연스럽게 진해짐.
