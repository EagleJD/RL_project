# THEORY.md — 이론 정리 노트

이 문서는 네트워크 보안 Self-Play RL 프로젝트에서 사용하는 이론적 개념을 정리합니다.
각 개념마다 **"이 프로젝트에서의 적용"** 항목을 포함합니다.

---

## 1. POSG (Partially Observable Stochastic Game)

### 정의

POSG는 다음 7-튜플로 정의됩니다:

$$\mathcal{G} = \langle \mathcal{N}, \mathcal{S}, \{\mathcal{A}_i\}_{i \in \mathcal{N}}, \mathcal{T}, \{R_i\}_{i \in \mathcal{N}}, \{\Omega_i\}_{i \in \mathcal{N}}, \{\mathcal{O}_i\}_{i \in \mathcal{N}} \rangle$$

| 기호 | 의미 |
|------|------|
| $\mathcal{N}$ | 에이전트 집합 |
| $\mathcal{S}$ | 전체 상태 공간 |
| $\mathcal{A}_i$ | 에이전트 $i$의 행동 공간 |
| $\mathcal{T}: \mathcal{S} \times \mathcal{A} \to \Delta(\mathcal{S})$ | 확률적 전이 함수 |
| $R_i: \mathcal{S} \times \mathcal{A} \to \mathbb{R}$ | 에이전트 $i$의 보상 함수 |
| $\Omega_i$ | 에이전트 $i$의 관측 공간 |
| $\mathcal{O}_i: \mathcal{S} \to \Delta(\Omega_i)$ | 에이전트 $i$의 관측 함수 |

### 이 프로젝트에서의 적용

- $\mathcal{N} = \{\text{공격자}, \text{방어자}\}$ (2인 게임)
- $\mathcal{S}$: 전체 상태 = (공격자 위치, hp1 위치, hp2 위치) → $16 \times 16 \times 16 = 4096$가지
- $\mathcal{A}_\text{공격자} = \{\uparrow, \downarrow, \leftarrow, \rightarrow\}$ (4가지)
- $\mathcal{A}_\text{방어자} = \{\text{hp1/hp2를 4방향 이동}, \text{정지}\}$ (9가지)
- $\Omega_\text{공격자}$: 현재 위치만 (허니팟 위치 **불가시**)
- $\Omega_\text{방어자}$: 전체 상태 (완전 관측)

---

## 2. Q-Learning 업데이트 규칙 (Bellman Equation)

### Bellman 최적 방정식

상태-행동 가치 함수 $Q^*(s, a)$는 다음 Bellman 최적 방정식을 만족합니다:

$$Q^*(s, a) = \mathbb{E}\left[r + \gamma \max_{a'} Q^*(s', a') \,\Big|\, s, a\right]$$

### Q-Learning 업데이트 규칙

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \underbrace{\left[r_{t+1} + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t)\right]}_{\text{TD 오차 (Temporal Difference Error)}}$$

| 기호 | 값 | 의미 |
|------|-----|------|
| $\alpha$ | 0.1 | 학습률 (learning rate) |
| $\gamma$ | 0.95 | 할인율 (discount factor) |
| $r_{t+1}$ | — | 즉각 보상 |
| $\max_{a'} Q(s_{t+1}, a')$ | — | 다음 상태의 최대 Q값 (부트스트래핑) |

### 종료 상태 처리

에피소드가 종료되면 ($\text{done} = \text{True}$) 미래 보상이 없으므로:

$$Q(s_T, a_T) \leftarrow Q(s_T, a_T) + \alpha \left[r_T - Q(s_T, a_T)\right]$$

### 이 프로젝트에서의 적용

공격자와 방어자 각각 독립적인 Q-테이블을 유지하며, 매 스텝 후 동시에 업데이트됩니다:

- **공격자 Q-테이블**: $16 \times 4 = 64$ 항목 (위치 × 4방향)
- **방어자 Q-테이블**: $4096 \times 9 = 36{,}864$ 항목 (복합상태 × 9행동)

---

## 3. Epsilon-Greedy 탐색-활용 트레이드오프

### 정책 정의

$$\pi_\epsilon(a|s) = \begin{cases} 1 - \epsilon + \frac{\epsilon}{|\mathcal{A}|} & a = \arg\max_{a'} Q(s, a') \\ \frac{\epsilon}{|\mathcal{A}|} & \text{otherwise} \end{cases}$$

### Epsilon 감쇠 스케줄

에피소드 수 $N$에 걸쳐 $\epsilon_0 = 1.0$에서 $\epsilon_\text{min} = 0.05$로 지수적 감쇠:

$$\epsilon_k = \epsilon_0 \cdot r^k, \quad r = \left(\frac{\epsilon_\text{min}}{\epsilon_0}\right)^{1/N}$$

에피소드 $k$에서의 epsilon 값:

$$\epsilon_k = 1.0 \times \left(\frac{0.05}{1.0}\right)^{k/10000} = 0.05^{k/10000}$$

### 탐색-활용 트레이드오프

| 단계 | $\epsilon$ 범위 | 행동 |
|------|------------|------|
| 초기 (탐색) | 1.0 → 0.5 | 거의 무작위 이동 → 환경 탐색 |
| 중반 (전환) | 0.5 → 0.1 | 학습된 패턴 + 일부 탐색 |
| 후기 (활용) | 0.1 → 0.05 | 대부분 학습된 최적 전략 사용 |

### 이 프로젝트에서의 적용

- 공격자: 초기에 무작위 경로 탐색 → 점차 TARGET으로 향하는 최적 경로 학습
- 방어자: 초기에 허니팟 무작위 이동 → 점차 공격자 경로를 차단하는 전략 학습
- 두 에이전트가 **동일한 epsilon 스케줄**을 공유하여 공정한 학습 진행

---

## 4. Self-Play의 원리와 Nash Equilibrium 수렴 직관

### Self-Play 정의

Self-Play는 에이전트가 **자기 자신(또는 동일한 알고리즘의 복사본)**과 대결하며 학습하는 방식입니다:

$$\pi_t^* = \text{BestResponse}(\pi_{t-1}^{\text{opponent}})$$

### Nash Equilibrium

2인 제로섬 게임에서 Nash Equilibrium $(\pi^*_1, \pi^*_2)$은:

$$V_1(\pi^*_1, \pi^*_2) \geq V_1(\pi_1, \pi^*_2) \quad \forall \pi_1$$
$$V_2(\pi^*_1, \pi^*_2) \geq V_2(\pi^*_1, \pi_2) \quad \forall \pi_2$$

즉, 어느 쪽도 일방적으로 전략을 바꿔서 이득을 볼 수 없는 균형점.

### 수렴 직관 (순환 학습)

Self-Play에서 두 에이전트는 서로의 전략에 반응하며 학습합니다:

```
공격자 전략 개선 → 방어자가 대응 학습 → 공격자가 재학습 → ...
```

이상적으로는 minimax 최적 전략으로 수렴하지만, tabular Q-learning에서는 비정상적(non-stationary) 환경 문제로 수렴이 보장되지 않습니다. 실제로는 두 에이전트가 **가위-바위-보처럼 순환**하는 경우도 발생합니다.

### 이 프로젝트에서의 적용

- 10,000 에피소드 동안 공격자와 방어자가 **동시에 업데이트**됨
- 완전한 Nash Eq. 수렴보다는 **상대방에 적응하는 경향성**을 학습하는 것이 목표
- 학습 곡선의 진동(oscillation)이 self-play의 특징적 현상

---

## 5. 부분 관측(Partial Observability)이 게임에 미치는 영향

### 완전 관측 vs 부분 관측

| | 완전 관측 (MDP) | 부분 관측 (POMDP/POSG) |
|---|---|---|
| 상태 | 에이전트가 전체 상태 파악 | 일부만 관측 |
| 최적 정책 | $\pi^*(s)$로 충분 | 신념 상태 $b(s)$ 필요 |
| 복잡도 | 낮음 | 높음 |

### 공격자의 부분 관측

공격자 관측: $o_t = \text{pos}_\text{attacker}$ (허니팟 위치 불포함)

실제 상태: $s_t = (\text{pos}_\text{attacker}, \text{pos}_\text{hp1}, \text{pos}_\text{hp2})$

공격자는 $\text{pos}_\text{hp1}, \text{pos}_\text{hp2}$를 모르므로, 마치 "지뢰밭"을 걷는 것처럼 어느 경로가 안전한지 알 수 없습니다.

### 이 프로젝트에서의 단순화

Tabular Q-learning으로 POMDP를 완전히 다루려면 신념 상태(belief state)가 필요합니다. 이 프로젝트에서는:

- 공격자 Q-테이블 상태 = **관측 값** (실제 상태가 아닌 위치 인덱스)
- 즉, 동일한 위치에서 다른 허니팟 배치를 구분하지 못함
- 이것이 "부분 관측"의 구현 방식: 공격자는 허니팟을 볼 수 없기 때문에 **경험적으로** 위험한 경로를 회피하는 법을 학습

---

## 6. 제로섬 게임과 Minimax 개념

### 제로섬 게임 정의

2인 제로섬 게임에서 두 에이전트의 보상 합은 항상 상수:

$$R_\text{공격자}(s, a) + R_\text{방어자}(s, a) = C \quad \forall s, a$$

이 프로젝트의 보상 구조:

| 이벤트 | 공격자 | 방어자 | 합계 |
|--------|--------|--------|------|
| TARGET 도달 | +10 | -10 | 0 |
| 허니팟 걸림 | -5 | +8 | **+3** (비제로섬!) |
| 턴 패널티 | -0.1 | 0 | -0.1 |

> **주의**: 이 프로젝트는 완전한 제로섬이 아닙니다. 허니팟 이벤트에서 합이 +3이므로 **일반합 게임(general-sum game)**에 가깝습니다. 이것은 설계상의 선택입니다 (DECISIONS.md 참조).

### Minimax 알고리즘

완전 정보 2인 제로섬 게임에서 최적 전략:

$$\pi^*_1 = \arg\max_{\pi_1} \min_{\pi_2} V(\pi_1, \pi_2)$$

$$\pi^*_2 = \arg\min_{\pi_2} \max_{\pi_1} V(\pi_1, \pi_2)$$

Von Neumann의 minimax 정리에 의해 이 두 값은 일치: $\max \min = \min \max$

### 이 프로젝트에서의 관계

- 이 프로젝트는 minimax를 직접 구현하지 않고, **독립적 Q-learning**으로 근사
- 두 에이전트가 Nash Eq.에 수렴한다면 minimax 전략과 일치할 것
- 실제로는 학습 곡선의 진동이 minimax 해 근처에서 진동하는 현상으로 관찰됨

---

## 7. 보상 함수 설계 원칙

보상 함수는 에이전트가 학습할 목표를 수치로 정의합니다:

$$R_\text{공격자} = \underbrace{-0.1}_{\text{시간 압박}} + \underbrace{+10 \cdot \mathbb{1}[\text{TARGET}]}_{\text{목표 달성}} + \underbrace{-5 \cdot \mathbb{1}[\text{허니팟}]}_{\text{실패 패널티}}$$

$$R_\text{방어자} = \underbrace{-10 \cdot \mathbb{1}[\text{TARGET}]}_{\text{방어 실패}} + \underbrace{+8 \cdot \mathbb{1}[\text{허니팟}]}_{\text{탐지 성공}}$$

시간 패널티 $-0.1$의 효과: 공격자가 불필요하게 배회하지 않고 최단 경로를 선호하게 유도
