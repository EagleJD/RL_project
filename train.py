"""
train.py — Self-Play 학습 루프

공격자(Attacker)와 방어자(Defender)가 10,000 에피소드 동안
번갈아 상대방의 전략에 반응하며 Q-learning으로 동시 학습.

실행 방법:
    python train.py

결과물 (results/ 폴더에 자동 저장):
    - attacker_rewards.npy
    - defender_rewards.npy
    - episode_lengths.npy
    - attacker_qtable.npy
    - defender_qtable.npy
    - reward_curves.png
    - attacker_value_heatmap.png
    - defender_strategy_heatmap.png
    - summary.png
"""

import numpy as np
import os
import time

from environment import NetworkSecurityEnv, NUM_ATTACKER_ACTIONS, NUM_DEFENDER_ACTIONS
from agent import QLearningAgent

# ──────────────────────────────────────────────
# 재현성을 위한 난수 시드 고정
# ──────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ──────────────────────────────────────────────
# 하이퍼파라미터
# ──────────────────────────────────────────────
NUM_EPISODES   = 10_000    # 총 학습 에피소드 수
LEARNING_RATE  = 0.1       # Q-learning 학습률 α
GAMMA          = 0.95      # 할인율 γ
EPSILON_START  = 1.0       # 초기 탐색률
EPSILON_MIN    = 0.05      # 탐색률 하한
LOG_INTERVAL   = 1_000     # 콘솔 로그 출력 간격 (에피소드 단위)

# 상태 공간 크기
ATTACKER_STATE_SIZE = 16    # 4×4 위치
DEFENDER_STATE_SIZE = 4096  # 16 × 16 × 16 (공격자위치 × hp1 × hp2)


def compute_epsilon_decay(num_episodes, eps_start, eps_min):
    """
    에피소드 종료 시 정확히 eps_min에 도달하도록 감쇠율 계산.
    eps_start * decay^num_episodes = eps_min
    → decay = (eps_min / eps_start)^(1 / num_episodes)
    """
    return (eps_min / eps_start) ** (1.0 / num_episodes)


def train():
    """Self-Play 학습 메인 함수"""
    print("=" * 65)
    print("  네트워크 보안 강화학습 Self-Play 시작")
    print(f"  에피소드: {NUM_EPISODES:,}  |  α={LEARNING_RATE}  |  γ={GAMMA}")
    print(f"  ε: {EPSILON_START} → {EPSILON_MIN} (지수 감쇠)")
    print("=" * 65)

    # ── 환경 초기화 ──────────────────────────
    env = NetworkSecurityEnv()

    # ── Epsilon 감쇠율 계산 ──────────────────
    epsilon_decay = compute_epsilon_decay(NUM_EPISODES, EPSILON_START, EPSILON_MIN)
    print(f"  에피소드당 ε 감쇠율: {epsilon_decay:.6f}\n")

    # ── 에이전트 초기화 ──────────────────────
    attacker = QLearningAgent(
        state_size=ATTACKER_STATE_SIZE,
        action_size=NUM_ATTACKER_ACTIONS,
        learning_rate=LEARNING_RATE,
        gamma=GAMMA,
        epsilon=EPSILON_START,
        epsilon_min=EPSILON_MIN,
        name="공격자",
    )

    defender = QLearningAgent(
        state_size=DEFENDER_STATE_SIZE,
        action_size=NUM_DEFENDER_ACTIONS,
        learning_rate=LEARNING_RATE,
        gamma=GAMMA,
        epsilon=EPSILON_START,
        epsilon_min=EPSILON_MIN,
        name="방어자",
    )

    # ── 학습 기록 버퍼 ───────────────────────
    attacker_rewards = np.zeros(NUM_EPISODES, dtype=np.float32)
    defender_rewards = np.zeros(NUM_EPISODES, dtype=np.float32)
    episode_lengths  = np.zeros(NUM_EPISODES, dtype=np.int32)

    # 에피소드 결과 추적 (TARGET 도달 / 허니팟 걸림 / 타임아웃)
    outcomes = {"target": 0, "honeypot": 0, "timeout": 0}

    start_time = time.time()

    # ════════════════════════════════════════════
    # 메인 학습 루프
    # ════════════════════════════════════════════
    for episode in range(NUM_EPISODES):

        # 에피소드 초기화
        a_state, d_state = env.reset()
        ep_a_reward = 0.0
        ep_d_reward = 0.0
        ep_length   = 0

        # ── 에피소드 내 스텝 루프 ─────────────
        while not env.done:
            # 각 에이전트 epsilon-greedy 행동 선택
            a_action = attacker.get_action(a_state)
            d_action = defender.get_action(d_state)

            # 환경 한 스텝 진행
            next_a_state, next_d_state, a_reward, d_reward, done = env.step(
                a_action, d_action
            )

            # 두 에이전트 동시 Q-테이블 업데이트 (self-play)
            attacker.update(a_state, a_action, a_reward, next_a_state, done)
            defender.update(d_state, d_action, d_reward, next_d_state, done)

            # 상태 전이
            a_state = next_a_state
            d_state = next_d_state

            ep_a_reward += a_reward
            ep_d_reward += d_reward
            ep_length   += 1

        # ── 에피소드 종료 처리 ────────────────

        # Epsilon 감쇠 (에피소드마다)
        attacker.decay_epsilon(epsilon_decay)
        defender.decay_epsilon(epsilon_decay)

        # 결과 분류
        if env.attacker_pos == env.target_pos:
            outcomes["target"] += 1
        elif env.attacker_pos in env.honeypot_positions:
            outcomes["honeypot"] += 1
        else:
            outcomes["timeout"] += 1

        # 기록 저장
        attacker_rewards[episode] = ep_a_reward
        defender_rewards[episode] = ep_d_reward
        episode_lengths[episode]  = ep_length

        # ── 주기적 콘솔 로그 ─────────────────
        if (episode + 1) % LOG_INTERVAL == 0:
            window = slice(max(0, episode - LOG_INTERVAL + 1), episode + 1)
            avg_a   = float(np.mean(attacker_rewards[window]))
            avg_d   = float(np.mean(defender_rewards[window]))
            avg_len = float(np.mean(episode_lengths[window]))
            elapsed = time.time() - start_time

            # 최근 구간 내 결과 비율
            recent_total    = LOG_INTERVAL
            target_rate  = outcomes["target"]  / recent_total * 100
            hp_rate      = outcomes["honeypot"] / recent_total * 100
            timeout_rate = outcomes["timeout"]  / recent_total * 100
            outcomes = {"target": 0, "honeypot": 0, "timeout": 0}  # 리셋

            print(
                f"[{episode+1:6d}/{NUM_EPISODES}] "
                f"공격자: {avg_a:+6.2f} | 방어자: {avg_d:+6.2f} | "
                f"길이: {avg_len:5.1f} | ε: {attacker.epsilon:.3f} | "
                f"TARGET {target_rate:.0f}% / HP {hp_rate:.0f}% / TO {timeout_rate:.0f}% | "
                f"{elapsed:.0f}s"
            )

    # ════════════════════════════════════════════
    # 학습 완료
    # ════════════════════════════════════════════
    total_time = time.time() - start_time
    print(f"\n{'='*65}")
    print(f"  학습 완료!  총 소요 시간: {total_time:.1f}초")
    print(f"  공격자 총 업데이트: {attacker.total_updates:,}")
    print(f"  방어자 총 업데이트: {defender.total_updates:,}")
    print(f"{'='*65}\n")

    # ── 결과 저장 ─────────────────────────────
    os.makedirs("results", exist_ok=True)

    np.save("results/attacker_rewards.npy", attacker_rewards)
    np.save("results/defender_rewards.npy", defender_rewards)
    np.save("results/episode_lengths.npy",  episode_lengths)
    attacker.save("results/attacker_qtable.npy")
    defender.save("results/defender_qtable.npy")

    print("데이터 저장 완료: results/*.npy")

    # ── 시각화 생성 ───────────────────────────
    from visualize import create_all_plots
    create_all_plots(
        attacker_rewards=attacker_rewards,
        defender_rewards=defender_rewards,
        episode_lengths=episode_lengths,
        attacker_qtable=attacker.q_table,
        defender_qtable=defender.q_table,
        env=env,
    )

    return attacker, defender


if __name__ == "__main__":
    train()
