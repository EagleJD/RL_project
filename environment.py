"""
environment.py — 네트워크 보안 강화학습 환경

4×4 그리드 기반 공격자 vs 방어자 2인 게임 환경.
공격자(Attacker): ENTRY에서 시작 → TARGET 도달 목표
방어자(Defender): 허니팟 2개를 이동시켜 공격자를 유인/탐지

그리드 레이아웃:
  행/열   0   1   2   3
    0  [  E   .   S   .  ]
    1  [  .   .   .   .  ]
    2  [  .   S   .   .  ]
    3  [  .   .   .   T  ]

E=진입점(0,0), T=목표(3,3), S=서버(장애물), .=빈 공간
"""

import numpy as np

# ──────────────────────────────────────────────
# 노드 타입 상수
# ──────────────────────────────────────────────
EMPTY    = 0
SERVER   = 1
HONEYPOT = 2
TARGET   = 3
ENTRY    = 4

# ──────────────────────────────────────────────
# 공격자 행동 (4방향 이동)
# ──────────────────────────────────────────────
ACTION_UP    = 0
ACTION_DOWN  = 1
ACTION_LEFT  = 2
ACTION_RIGHT = 3
NUM_ATTACKER_ACTIONS = 4

# ──────────────────────────────────────────────
# 방어자 행동
#   0~3 : 허니팟 0을 상/하/좌/우로 이동
#   4~7 : 허니팟 1을 상/하/좌/우로 이동
#   8   : 정지 (현재 배치 유지)
# ──────────────────────────────────────────────
DEFENDER_STAY        = 8
NUM_DEFENDER_ACTIONS = 9

# 행동 방향 벡터: [UP, DOWN, LEFT, RIGHT]
DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]

GRID_SIZE = 4
MAX_STEPS = 50  # 에피소드 최대 길이


class NetworkSecurityEnv:
    """
    4×4 그리드 기반 네트워크 보안 게임 환경

    공격자 관측 (부분):  현재 위치만 (허니팟 위치 미공개)
    방어자 관측 (완전):  공격자 위치 + 허니팟 2개 위치
    """

    def __init__(self):
        self.grid_size = GRID_SIZE
        self.max_steps = MAX_STEPS

        # 고정 서버 위치 (이동 불가 장애물)
        self.server_positions = frozenset([(0, 2), (2, 1)])

        # 고정 진입점·목표 위치
        self.entry_pos  = (0, 0)
        self.target_pos = (3, 3)

        # 허니팟 배치 가능 위치 사전 계산 (서버·진입점·목표 제외)
        self.valid_hp_positions = self._compute_valid_positions()

        # 상태/행동 공간 크기 (외부 참조용)
        self.attacker_state_size = GRID_SIZE * GRID_SIZE          # 16
        self.defender_state_size = 16 * 16 * 16                   # 4096

        self.reset()

    # ──────────────────────────────────────────
    # 초기화
    # ──────────────────────────────────────────

    def _compute_valid_positions(self):
        """허니팟을 배치할 수 있는 유효한 위치 목록 반환"""
        positions = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                pos = (r, c)
                if (pos not in self.server_positions
                        and pos != self.entry_pos
                        and pos != self.target_pos):
                    positions.append(pos)
        return positions

    def reset(self):
        """
        에피소드 초기화.
        Returns:
            attacker_state (int): 공격자 초기 상태 인덱스
            defender_state (int): 방어자 초기 상태 인덱스
        """
        # 공격자: 진입점에서 시작
        self.attacker_pos = self.entry_pos

        # 방어자: 허니팟 2개를 유효한 위치에 랜덤 배치
        indices = np.random.choice(len(self.valid_hp_positions), size=2, replace=False)
        self.honeypot_positions = [
            self.valid_hp_positions[int(indices[0])],
            self.valid_hp_positions[int(indices[1])],
        ]

        self.steps = 0
        self.done  = False

        return self.get_attacker_state(), self.get_defender_state()

    # ──────────────────────────────────────────
    # 상태 인코딩
    # ──────────────────────────────────────────

    def get_attacker_state(self):
        """
        공격자 상태 (부분 관측): 현재 위치 인덱스만 반환.
        허니팟 위치는 포함하지 않음 → 공격자는 허니팟을 볼 수 없음.
        Returns: int in [0, 15]
        """
        r, c = self.attacker_pos
        return r * self.grid_size + c

    def get_defender_state(self):
        """
        방어자 상태 (완전 관측):
        (공격자 위치, hp1 위치, hp2 위치)를 단일 정수로 인코딩.
        인코딩: a_idx * 256 + h1_idx * 16 + h2_idx
        최대값: 15*256 + 15*16 + 15 = 4095
        Returns: int in [0, 4095]
        """
        ar, ac = self.attacker_pos
        h1r, h1c = self.honeypot_positions[0]
        h2r, h2c = self.honeypot_positions[1]

        a_idx  = ar  * self.grid_size + ac
        h1_idx = h1r * self.grid_size + h1c
        h2_idx = h2r * self.grid_size + h2c

        return a_idx * 256 + h1_idx * 16 + h2_idx

    # ──────────────────────────────────────────
    # 스텝
    # ──────────────────────────────────────────

    def step(self, attacker_action, defender_action):
        """
        한 턴 진행: 방어자 행동 → 공격자 행동 → 보상 계산

        Args:
            attacker_action (int): 0~3 (UP/DOWN/LEFT/RIGHT)
            defender_action (int): 0~8

        Returns:
            next_attacker_state (int)
            next_defender_state (int)
            attacker_reward    (float)
            defender_reward    (float)
            done               (bool)
        """
        if self.done:
            raise ValueError("에피소드가 종료되었습니다. reset()을 호출하세요.")

        self.steps += 1

        # ① 방어자 행동 먼저 적용 (허니팟 재배치)
        self._apply_defender_action(defender_action)

        # ② 공격자 행동 적용 및 보상 계산
        a_reward, d_reward = self._apply_attacker_action(attacker_action)

        # 최대 스텝 초과 시 강제 종료
        if self.steps >= self.max_steps and not self.done:
            self.done = True

        return (
            self.get_attacker_state(),
            self.get_defender_state(),
            a_reward,
            d_reward,
            self.done,
        )

    def _apply_defender_action(self, action):
        """
        방어자 행동 적용: 지정한 허니팟을 방향으로 한 칸 이동.
        이동 불가 조건 (서버/진입점/목표/다른 허니팟/범위 밖)이면 무시.
        """
        if action == DEFENDER_STAY:
            return

        hp_idx  = action // 4   # 이동할 허니팟 인덱스 (0 또는 1)
        dir_idx = action % 4    # 이동 방향

        r, c   = self.honeypot_positions[hp_idx]
        dr, dc = DIRECTIONS[dir_idx]
        nr, nc = r + dr, c + dc

        other_hp = self.honeypot_positions[1 - hp_idx]

        # 유효성 검사: 범위 내, 서버/진입점/목표 아님, 다른 허니팟과 겹치지 않음
        if (0 <= nr < self.grid_size
                and 0 <= nc < self.grid_size
                and (nr, nc) not in self.server_positions
                and (nr, nc) != self.entry_pos
                and (nr, nc) != self.target_pos
                and (nr, nc) != other_hp):
            self.honeypot_positions[hp_idx] = (nr, nc)

    def _apply_attacker_action(self, action):
        """
        공격자 행동 적용 및 즉각 보상 계산.

        보상 테이블:
          - 매 스텝:       공격자 -0.1 (시간 패널티)
          - TARGET 도달:   공격자 +10, 방어자 -10
          - 허니팟 걸림:   공격자 -5,  방어자 +8

        Returns:
            (attacker_reward, defender_reward)
        """
        r, c   = self.attacker_pos
        dr, dc = DIRECTIONS[action]
        nr, nc = r + dr, c + dc

        # 벽 또는 서버 충돌 → 현재 위치 유지
        if (nr < 0 or nr >= self.grid_size
                or nc < 0 or nc >= self.grid_size
                or (nr, nc) in self.server_positions):
            nr, nc = r, c

        self.attacker_pos = (nr, nc)

        # 기본 시간 패널티
        a_reward = -0.1
        d_reward = 0.0

        if self.attacker_pos == self.target_pos:
            # 공격자가 목표 달성
            a_reward += 10.0
            d_reward += -10.0
            self.done = True
        elif self.attacker_pos in self.honeypot_positions:
            # 공격자가 허니팟에 걸림
            a_reward += -5.0
            d_reward += 8.0
            self.done = True

        return a_reward, d_reward

    # ──────────────────────────────────────────
    # 시각화 보조
    # ──────────────────────────────────────────

    def render(self):
        """현재 그리드 상태를 텍스트로 출력 (공격자/방어자 시점 병렬)"""
        # 두 시점용 그리드 초기화
        a_view = [['.' for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        d_view = [['.' for _ in range(self.grid_size)] for _ in range(self.grid_size)]

        for view in (a_view, d_view):
            # 서버
            for sr, sc in self.server_positions:
                view[sr][sc] = 'S'
            # 목표·진입점
            tr, tc = self.target_pos
            view[tr][tc] = 'T'
            er, ec = self.entry_pos
            if view[er][ec] == '.':
                view[er][ec] = 'E'

        # 방어자 시점에만 허니팟 표시
        for hr, hc in self.honeypot_positions:
            d_view[hr][hc] = 'H'

        # 공격자 현재 위치 (양쪽 시점 모두 표시)
        ar, ac = self.attacker_pos
        a_view[ar][ac] = 'A'
        d_view[ar][ac] = 'A'

        print(f"\n=== Step {self.steps} ===")
        print("공격자 시점         방어자 시점")
        sep = "  "
        for i in range(self.grid_size):
            row_a = ' '.join(a_view[i])
            row_d = ' '.join(d_view[i])
            print(f"  [{row_a}]{sep}  [{row_d}]")
        print()

    def get_grid_array(self, defender_perspective=True):
        """
        시각화용 numpy 배열 반환.
        defender_perspective=True  → 허니팟 포함
        defender_perspective=False → 허니팟 숨김 (공격자 시점)
        """
        grid = np.zeros((self.grid_size, self.grid_size), dtype=int)

        for sr, sc in self.server_positions:
            grid[sr, sc] = SERVER
        tr, tc = self.target_pos
        grid[tr, tc] = TARGET
        er, ec = self.entry_pos
        grid[er, ec] = ENTRY

        if defender_perspective:
            for hr, hc in self.honeypot_positions:
                grid[hr, hc] = HONEYPOT

        return grid
