"""
visualize.py — 학습 결과 시각화

train.py 실행 후 results/*.npy 파일을 불러와
matplotlib으로 학습 곡선과 전략 히트맵을 생성·저장.

단독 실행 시:
    python visualize.py

train.py에서 자동 호출도 가능 (create_all_plots 함수).

저장 파일:
    results/reward_curves.png          — 공격자·방어자 보상 곡선
    results/attacker_value_heatmap.png — 공격자 가치 함수 + 최적 경로
    results/defender_strategy_heatmap.png — 방어자 허니팟 선호 위치
    results/summary.png                — 종합 요약 대시보드
"""

import numpy as np
import os
import platform

import matplotlib
matplotlib.use("Agg")          # GUI 없이 파일로만 저장 (서버/스크립트 환경 대응)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── 한글 폰트 설정 (OS별 자동 선택) ──────────────────────
_os = platform.system()
if _os == "Windows":
    plt.rcParams["font.family"] = "Malgun Gothic"
elif _os == "Darwin":
    plt.rcParams["font.family"] = "AppleGothic"
else:
    # Linux: 한글 폰트 없으면 DejaVu로 폴백 (한글은 깨질 수 있음)
    plt.rcParams["font.family"] = "DejaVu Sans"

plt.rcParams["axes.unicode_minus"] = False   # 마이너스 부호 깨짐 방지

GRID_SIZE = 4
ACTION_ARROWS = ["↑", "↓", "←", "→"]       # 행동 인덱스 → 화살표 기호


# ──────────────────────────────────────────────
# 유틸리티
# ──────────────────────────────────────────────

def smooth(data, window=200):
    """
    이동 평균(moving average)으로 보상 곡선 스무딩.
    np.convolve mode='same'을 사용해 입력과 동일한 길이 반환.
    """
    if len(data) < window:
        return data.copy()
    kernel = np.ones(window) / window
    return np.convolve(data.astype(np.float64), kernel, mode="same")


def _draw_grid_labels(ax, env, grid_vals, fontsize=10):
    """
    히트맵 위에 셀 레이블(E/T/S/값)을 겹쳐 그리는 공통 헬퍼.

    Args:
        ax        : matplotlib Axes
        env       : NetworkSecurityEnv 인스턴스
        grid_vals : 각 셀에 표시할 텍스트 (None이면 레이블만)
        fontsize  : 텍스트 폰트 크기
    """
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            pos = (r, c)
            if pos in env.server_positions:
                ax.text(c, r, "S", ha="center", va="center",
                        fontsize=14, color="white", fontweight="bold")
            elif pos == env.target_pos:
                ax.text(c, r, "T", ha="center", va="center",
                        fontsize=14, color="white", fontweight="bold")
            elif pos == env.entry_pos:
                ax.text(c, r, "E", ha="center", va="center",
                        fontsize=14, color="white", fontweight="bold")
            elif grid_vals is not None:
                label = grid_vals[r, c]
                ax.text(c, r, label, ha="center", va="center",
                        fontsize=fontsize, color="black")


# ──────────────────────────────────────────────
# 플롯 1: 보상 학습 곡선
# ──────────────────────────────────────────────

def plot_reward_curves(attacker_rewards, defender_rewards,
                       save_path="results/reward_curves.png"):
    """공격자·방어자 에피소드 보상 학습 곡선 저장"""

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    episodes = np.arange(len(attacker_rewards))

    for ax, rewards, color, dark_color, label in [
        (axes[0], attacker_rewards, "#FF9999", "#CC0000", "공격자(Attacker)"),
        (axes[1], defender_rewards, "#9999FF", "#0000CC", "방어자(Defender)"),
    ]:
        # 원시 보상 (반투명 얇은 선)
        ax.plot(episodes, rewards, alpha=0.15, color=color, linewidth=0.6, label="원시 보상")

        # 이동 평균 (굵은 선)
        sm = smooth(rewards, window=200)
        ax.plot(episodes, sm, color=dark_color, linewidth=2.0, label="이동 평균(200)")

        ax.axhline(y=0, color="black", linestyle="--", alpha=0.3, linewidth=0.8)
        ax.set_title(f"{label} 에피소드 누적 보상", fontsize=13, fontweight="bold")
        ax.set_xlabel("에피소드", fontsize=10)
        ax.set_ylabel("누적 보상", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {save_path}")


# ──────────────────────────────────────────────
# 플롯 2: 공격자 가치 함수 히트맵
# ──────────────────────────────────────────────

def plot_attacker_value_heatmap(attacker_qtable, env,
                                 save_path="results/attacker_value_heatmap.png"):
    """
    공격자가 학습한 상태 가치 V(s) = max_a Q(s,a) 히트맵.
    왼쪽: 가치 + 최적 행동 화살표
    오른쪽: 4방향 행동별 Q값 막대 시각화
    """

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 각 위치의 가치·최적행동 계산
    value_grid  = np.zeros((GRID_SIZE, GRID_SIZE))
    best_action = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            s = r * GRID_SIZE + c
            value_grid[r, c]  = np.max(attacker_qtable[s])
            best_action[r, c] = np.argmax(attacker_qtable[s])

    # ── 왼쪽: V(s) 히트맵 + 최적행동 화살표 ──
    ax1 = axes[0]
    im1 = ax1.imshow(value_grid, cmap="RdYlGn", aspect="equal", vmin=value_grid.min())
    plt.colorbar(im1, ax=ax1, label="V(s) = max Q(s,a)")

    # 셀 레이블: 고정 셀은 기호, 나머지는 화살표+값
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            pos = (r, c)
            if pos in env.server_positions:
                ax1.text(c, r, "S", ha="center", va="center",
                         fontsize=14, color="white", fontweight="bold")
            elif pos == env.target_pos:
                ax1.text(c, r, "T", ha="center", va="center",
                         fontsize=14, color="white", fontweight="bold")
            elif pos == env.entry_pos:
                ax1.text(c, r, "E", ha="center", va="center",
                         fontsize=14, color="white", fontweight="bold")
            else:
                arrow = ACTION_ARROWS[best_action[r, c]]
                val   = value_grid[r, c]
                ax1.text(c, r, f"{arrow}\n{val:.2f}", ha="center", va="center",
                         fontsize=10)

    ax1.set_title("공격자 가치 함수 V(s)\n(화살표=최적 행동, 숫자=가치)", fontsize=11, fontweight="bold")
    ax1.set_xticks(range(GRID_SIZE))
    ax1.set_yticks(range(GRID_SIZE))
    ax1.set_xticklabels([f"col{i}" for i in range(GRID_SIZE)])
    ax1.set_yticklabels([f"row{i}" for i in range(GRID_SIZE)])

    # ── 오른쪽: 행동별 Q값 평균 히트맵 ──────
    ax2 = axes[1]
    avg_q = attacker_qtable.reshape(GRID_SIZE, GRID_SIZE, -1).mean(axis=2)
    im2 = ax2.imshow(avg_q, cmap="Blues", aspect="equal")
    plt.colorbar(im2, ax=ax2, label="행동별 Q값 평균")

    label_grid = np.empty((GRID_SIZE, GRID_SIZE), dtype=object)
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            label_grid[r, c] = f"{avg_q[r,c]:.2f}"

    _draw_grid_labels(ax2, env, label_grid, fontsize=10)

    ax2.set_title("공격자 평균 Q값\n(4방향 행동 평균)", fontsize=11, fontweight="bold")
    ax2.set_xticks(range(GRID_SIZE))
    ax2.set_yticks(range(GRID_SIZE))
    ax2.set_xticklabels([f"col{i}" for i in range(GRID_SIZE)])
    ax2.set_yticklabels([f"row{i}" for i in range(GRID_SIZE)])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {save_path}")


# ──────────────────────────────────────────────
# 플롯 3: 방어자 전략 히트맵
# ──────────────────────────────────────────────

def plot_defender_strategy_heatmap(defender_qtable, env,
                                    save_path="results/defender_strategy_heatmap.png"):
    """
    방어자의 각 허니팟 위치에 대한 선호도 히트맵.

    방어자 상태: a_idx*256 + h1_idx*16 + h2_idx
    hp1_preference[h1_idx] = 해당 허니팟 위치가 state에 등장할 때의 평균 max Q값
    → 값이 높을수록 방어자가 해당 위치를 "좋은 상태"로 평가 = 선호하는 위치
    """

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    DEFENDER_STATE_SIZE = 4096

    # hp1 / hp2 위치별 평균 최대 Q값 집계
    hp1_sum   = np.zeros(GRID_SIZE * GRID_SIZE)
    hp1_count = np.zeros(GRID_SIZE * GRID_SIZE)
    hp2_sum   = np.zeros(GRID_SIZE * GRID_SIZE)
    hp2_count = np.zeros(GRID_SIZE * GRID_SIZE)

    for state in range(DEFENDER_STATE_SIZE):
        h2_idx = state % 16
        h1_idx = (state // 16) % 16
        max_q  = float(np.max(defender_qtable[state]))

        hp1_sum[h1_idx]   += max_q
        hp1_count[h1_idx] += 1
        hp2_sum[h2_idx]   += max_q
        hp2_count[h2_idx] += 1

    # 평균 계산 (방문 없는 인덱스는 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        hp1_avg = np.where(hp1_count > 0, hp1_sum / hp1_count, 0.0)
        hp2_avg = np.where(hp2_count > 0, hp2_sum / hp2_count, 0.0)

    hp1_grid = hp1_avg.reshape(GRID_SIZE, GRID_SIZE)
    hp2_grid = hp2_avg.reshape(GRID_SIZE, GRID_SIZE)

    for ax, grid, hp_label in [
        (axes[0], hp1_grid, "허니팟 1"),
        (axes[1], hp2_grid, "허니팟 2"),
    ]:
        im = ax.imshow(grid, cmap="YlOrRd", aspect="equal")
        plt.colorbar(im, ax=ax, label="평균 max Q (높을수록 선호)")

        # 셀 값 레이블
        label_grid = np.empty((GRID_SIZE, GRID_SIZE), dtype=object)
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                label_grid[r, c] = f"{grid[r,c]:.2f}"

        _draw_grid_labels(ax, env, label_grid, fontsize=9)

        ax.set_title(
            f"방어자 {hp_label} 선호 위치\n(밝을수록 방어자가 선호하는 위치)",
            fontsize=11, fontweight="bold"
        )
        ax.set_xticks(range(GRID_SIZE))
        ax.set_yticks(range(GRID_SIZE))
        ax.set_xticklabels([f"col{i}" for i in range(GRID_SIZE)])
        ax.set_yticklabels([f"row{i}" for i in range(GRID_SIZE)])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {save_path}")


# ──────────────────────────────────────────────
# 플롯 4: 종합 요약 대시보드
# ──────────────────────────────────────────────

def plot_summary(attacker_rewards, defender_rewards, episode_lengths,
                 attacker_qtable, env,
                 save_path="results/summary.png"):
    """6패널 종합 요약 대시보드"""

    fig = plt.figure(figsize=(18, 11))
    fig.suptitle("네트워크 보안 Self-Play RL — 학습 결과 요약",
                 fontsize=15, fontweight="bold", y=1.01)

    ax1 = fig.add_subplot(2, 3, 1)   # 공격자 보상
    ax2 = fig.add_subplot(2, 3, 2)   # 방어자 보상
    ax3 = fig.add_subplot(2, 3, 3)   # 에피소드 길이
    ax4 = fig.add_subplot(2, 3, 4)   # 공격자 최적 전략
    ax5 = fig.add_subplot(2, 3, 5)   # 구간별 성공률
    ax6 = fig.add_subplot(2, 3, 6)   # Q값 분포

    n = len(attacker_rewards)
    episodes = np.arange(n)

    # ── 패널 1: 공격자 보상 ──
    sm_a = smooth(attacker_rewards, 300)
    ax1.plot(episodes, attacker_rewards, alpha=0.1, color="#FF9999", linewidth=0.4)
    ax1.plot(episodes, sm_a, color="#CC0000", linewidth=1.8, label="이동평균(300)")
    ax1.axhline(0, color="k", ls="--", alpha=0.3, lw=0.8)
    ax1.set_title("공격자 보상", fontsize=11, fontweight="bold")
    ax1.set_xlabel("에피소드")
    ax1.set_ylabel("누적 보상")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.25)

    # ── 패널 2: 방어자 보상 ──
    sm_d = smooth(defender_rewards, 300)
    ax2.plot(episodes, defender_rewards, alpha=0.1, color="#9999FF", linewidth=0.4)
    ax2.plot(episodes, sm_d, color="#0000CC", linewidth=1.8, label="이동평균(300)")
    ax2.axhline(0, color="k", ls="--", alpha=0.3, lw=0.8)
    ax2.set_title("방어자 보상", fontsize=11, fontweight="bold")
    ax2.set_xlabel("에피소드")
    ax2.set_ylabel("누적 보상")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.25)

    # ── 패널 3: 에피소드 길이 ──
    sm_len = smooth(episode_lengths.astype(float), 300)
    ax3.plot(episodes, episode_lengths, alpha=0.1, color="#99CC99", linewidth=0.4)
    ax3.plot(episodes, sm_len, color="#006600", linewidth=1.8, label="이동평균(300)")
    ax3.set_title("에피소드 길이 (스텝 수)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("에피소드")
    ax3.set_ylabel("스텝 수")
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.25)

    # ── 패널 4: 공격자 최적 전략 히트맵 ──
    value_grid  = np.zeros((GRID_SIZE, GRID_SIZE))
    best_action = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            s = r * GRID_SIZE + c
            value_grid[r, c]  = np.max(attacker_qtable[s])
            best_action[r, c] = np.argmax(attacker_qtable[s])

    im4 = ax4.imshow(value_grid, cmap="RdYlGn", aspect="equal")
    plt.colorbar(im4, ax=ax4, label="V(s)")

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            pos = (r, c)
            if pos in env.server_positions:
                ax4.text(c, r, "S", ha="center", va="center",
                         fontsize=12, color="white", fontweight="bold")
            elif pos == env.target_pos:
                ax4.text(c, r, "T", ha="center", va="center",
                         fontsize=12, color="white", fontweight="bold")
            elif pos == env.entry_pos:
                ax4.text(c, r, "E", ha="center", va="center",
                         fontsize=12, color="white", fontweight="bold")
            else:
                ax4.text(c, r, ACTION_ARROWS[best_action[r, c]],
                         ha="center", va="center", fontsize=16)

    ax4.set_title("공격자 최적 전략\n(화살표=greedy 행동)", fontsize=11, fontweight="bold")
    ax4.set_xticks(range(GRID_SIZE))
    ax4.set_yticks(range(GRID_SIZE))

    # ── 패널 5: 구간별 성공률 추이 ──
    window = max(200, n // 50)
    step   = window // 2
    target_rates  = []
    hp_rates      = []
    x_centers     = []

    for i in range(0, n - window + 1, step):
        chunk = attacker_rewards[i : i + window]
        # 공격자 큰 양의 보상(>5) → TARGET 도달
        # 공격자 큰 음의 보상(<-3) → 허니팟 걸림
        target_rates.append(np.mean(chunk > 5.0) * 100)
        hp_rates.append(np.mean(chunk < -3.0) * 100)
        x_centers.append(i + window // 2)

    ax5.plot(x_centers, target_rates, "r-o", markersize=3,
             linewidth=1.5, label="공격자 성공률 (TARGET)")
    ax5.plot(x_centers, hp_rates,     "b-o", markersize=3,
             linewidth=1.5, label="방어자 성공률 (HP탐지)")
    ax5.set_title("구간별 성공률 변화 (%)", fontsize=11, fontweight="bold")
    ax5.set_xlabel("에피소드")
    ax5.set_ylabel("성공률 (%)")
    ax5.set_ylim(0, 100)
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.25)

    # ── 패널 6: Q값 분포 ──
    nonzero_q = attacker_qtable[attacker_qtable != 0.0]
    if len(nonzero_q) > 0:
        ax6.hist(nonzero_q, bins=30, color="#9966CC", alpha=0.75, edgecolor="black", linewidth=0.4)
    ax6.axvline(x=0, color="red", linestyle="--", alpha=0.5)
    ax6.set_title("공격자 Q값 분포\n(0 제외)", fontsize=11, fontweight="bold")
    ax6.set_xlabel("Q값")
    ax6.set_ylabel("빈도")
    ax6.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  저장: {save_path}")


# ──────────────────────────────────────────────
# 공개 인터페이스
# ──────────────────────────────────────────────

def create_all_plots(attacker_rewards, defender_rewards, episode_lengths,
                     attacker_qtable, defender_qtable, env):
    """모든 시각화 플롯 생성 및 results/ 폴더에 저장"""
    os.makedirs("results", exist_ok=True)
    print("\n시각화 생성 중...")

    plot_reward_curves(attacker_rewards, defender_rewards)
    plot_attacker_value_heatmap(attacker_qtable, env)
    plot_defender_strategy_heatmap(defender_qtable, env)
    plot_summary(attacker_rewards, defender_rewards, episode_lengths, attacker_qtable, env)

    print("\n모든 플롯 저장 완료:")
    print("  results/reward_curves.png")
    print("  results/attacker_value_heatmap.png")
    print("  results/defender_strategy_heatmap.png")
    print("  results/summary.png")


# ── 단독 실행 진입점 ──────────────────────────
if __name__ == "__main__":
    print("저장된 결과 불러오는 중...")
    attacker_rewards = np.load("results/attacker_rewards.npy")
    defender_rewards = np.load("results/defender_rewards.npy")
    episode_lengths  = np.load("results/episode_lengths.npy")
    attacker_qtable  = np.load("results/attacker_qtable.npy")
    defender_qtable  = np.load("results/defender_qtable.npy")

    from environment import NetworkSecurityEnv
    env = NetworkSecurityEnv()

    create_all_plots(
        attacker_rewards, defender_rewards, episode_lengths,
        attacker_qtable, defender_qtable, env,
    )
