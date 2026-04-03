"""
agent.py — Tabular Q-Learning 에이전트

상태-행동 가치 함수 Q(s,a)를 numpy 배열(테이블)로 관리.
DQN 등 신경망 없이 순수 테이블 기반으로 구현.

업데이트 규칙 (Bellman):
  Q(s,a) ← Q(s,a) + α [ r + γ·max_a' Q(s',a') − Q(s,a) ]
"""

import numpy as np


class QLearningAgent:
    """
    Tabular Q-Learning 에이전트.

    Attributes:
        state_size  (int):   상태 공간 크기
        action_size (int):   행동 공간 크기
        lr          (float): 학습률 α
        gamma       (float): 할인율 γ
        epsilon     (float): 현재 탐색률
        epsilon_min (float): 탐색률 하한
        q_table     (ndarray): shape = (state_size, action_size)
    """

    def __init__(
        self,
        state_size,
        action_size,
        learning_rate=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        name="Agent",
    ):
        self.state_size  = state_size
        self.action_size = action_size
        self.lr          = learning_rate
        self.gamma       = gamma
        self.epsilon     = epsilon
        self.epsilon_min = epsilon_min
        self.name        = name

        # Q-테이블: 모든 Q값을 0으로 초기화
        # shape: (상태 수, 행동 수)
        self.q_table = np.zeros((state_size, action_size), dtype=np.float64)

        # 학습 통계 (디버깅용)
        self.total_updates = 0

    # ──────────────────────────────────────────
    # 행동 선택
    # ──────────────────────────────────────────

    def get_action(self, state, greedy=False):
        """
        Epsilon-greedy 정책으로 행동 선택.

        Args:
            state  (int):  현재 상태 인덱스
            greedy (bool): True이면 항상 최적 행동 (평가/시연용)

        Returns:
            action (int): 선택된 행동 인덱스
        """
        if not greedy and np.random.random() < self.epsilon:
            # 탐색(exploration): 균등 무작위 행동
            return np.random.randint(self.action_size)

        # 활용(exploitation): Q값 최대 행동 선택
        # 동점(tie)이 있을 경우 무작위 tie-breaking으로 편향 방지
        q_vals      = self.q_table[state]
        max_q       = np.max(q_vals)
        best_actions = np.where(q_vals == max_q)[0]
        return int(np.random.choice(best_actions))

    # ──────────────────────────────────────────
    # Q-테이블 업데이트
    # ──────────────────────────────────────────

    def update(self, state, action, reward, next_state, done):
        """
        Bellman 방정식으로 Q(s,a) 업데이트.

        Q(s,a) ← Q(s,a) + α [target − Q(s,a)]

        target = r                           (done=True일 때)
               = r + γ · max_a' Q(s',a')    (done=False일 때)

        Args:
            state      (int):   현재 상태
            action     (int):   선택한 행동
            reward     (float): 즉각 보상
            next_state (int):   다음 상태
            done       (bool):  에피소드 종료 여부
        """
        current_q = self.q_table[state, action]

        if done:
            # 종료 상태: 미래 보상 없음 (다음 상태의 V=0)
            td_target = reward
        else:
            # 다음 상태의 최대 Q값으로 부트스트래핑 (greedy backup)
            td_target = reward + self.gamma * np.max(self.q_table[next_state])

        # TD 오차 계산 및 Q값 갱신
        td_error = td_target - current_q
        self.q_table[state, action] += self.lr * td_error

        self.total_updates += 1

    # ──────────────────────────────────────────
    # Epsilon 감쇠
    # ──────────────────────────────────────────

    def decay_epsilon(self, decay_rate):
        """
        탐색률 epsilon을 지수적으로 감쇠.
        epsilon_min 아래로 내려가지 않도록 클리핑.

        Args:
            decay_rate (float): 에피소드당 감쇠율 (0 < rate < 1)
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * decay_rate)

    # ──────────────────────────────────────────
    # 가치 조회
    # ──────────────────────────────────────────

    def get_value(self, state):
        """
        상태 가치 V(s) = max_a Q(s,a) 반환.

        Args:
            state (int): 상태 인덱스

        Returns:
            float: 상태 가치
        """
        return float(np.max(self.q_table[state]))

    def get_policy(self, state):
        """
        현재 greedy 정책: argmax_a Q(s,a) 반환.

        Args:
            state (int): 상태 인덱스

        Returns:
            int: 최적 행동 인덱스
        """
        return int(np.argmax(self.q_table[state]))

    # ──────────────────────────────────────────
    # 저장·불러오기
    # ──────────────────────────────────────────

    def save(self, filepath):
        """Q-테이블을 .npy 파일로 저장"""
        np.save(filepath, self.q_table)

    def load(self, filepath):
        """저장된 .npy 파일에서 Q-테이블 불러오기"""
        self.q_table = np.load(filepath)

    def __repr__(self):
        return (
            f"QLearningAgent(name={self.name!r}, "
            f"states={self.state_size}, actions={self.action_size}, "
            f"ε={self.epsilon:.3f}, updates={self.total_updates})"
        )
