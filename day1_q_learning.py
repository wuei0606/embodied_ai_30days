import numpy as np
import gymnasium as gym
import math

# 1. 创建倒立摆环境
env = gym.make("CartPole-v1")

# 2. 定义状态离散化函数（把连续的状态值分到不同的“桶”里）
def discretize_state(state, bins):
    """
    state: [小车位置, 小车速度, 摆杆角度, 摆杆角速度]
    bins: 每个状态维度的分桶规则
    """
    return tuple(np.digitize(state[i], bins[i]) for i in range(4))

# 3. 设置分桶数量（每个状态维度分成10个区间）
bins = [
    np.linspace(-4.8, 4.8, 10),    # 小车位置
    np.linspace(-5, 5, 10),        # 小车速度
    np.linspace(-0.418, 0.418, 10),# 摆杆角度
    np.linspace(-5, 5, 10)         # 摆杆角速度
]

# 4. 初始化Q表（状态空间维度 x 动作空间维度）
# 每个状态分10个桶，索引范围是1~10，所以Q表维度是11
q_table = np.zeros([11, 11, 11, 11, 2])

# 5. 设置超参数
learning_rate = 0.1     # 学习率
gamma = 0.99            # 折扣因子（未来奖励的权重）
epsilon = 1.0           # 探索率（一开始多随机尝试）
min_epsilon = 0.01      # 最小探索率
epsilon_decay = 0.9995  # 探索率衰减系数
episodes = 20000        # 训练回合数

# 6. 主训练循环
print("开始训练...")
for episode in range(episodes):
    state, _ = env.reset()
    discrete_state = discretize_state(state, bins)
    done = False
    total_reward = 0

    while not done:
        # 探索 vs 利用
        if np.random.uniform(0, 1) < epsilon:
            # 探索：随机选动作
            action = env.action_space.sample()
        else:
            # 利用：选Q表中当前状态下价值最高的动作
            action = np.argmax(q_table[discrete_state])

        # 执行动作，获取下一个状态和奖励
        next_state, reward, done, truncated, _ = env.step(action)
        next_discrete_state = discretize_state(next_state, bins)

        # 更新Q表（核心公式）
        best_next_action_value = np.max(q_table[next_discrete_state])
        q_table[discrete_state + (action,)] = (1 - learning_rate) * q_table[discrete_state + (action,)] + learning_rate * (reward + gamma * best_next_action_value)

        discrete_state = next_discrete_state
        total_reward += reward

    # 衰减探索率
    epsilon = max(min_epsilon, epsilon * epsilon_decay)

    # 每1000个回合打印一次进度
    if episode % 1000 == 0:
       print(f"回合 {episode:5d} | 总奖励: {total_reward:3.0f} | 探索率: {epsilon:.3f}")
print("训练完成！")

# 7. 测试训练好的智能体
print("开始测试...")
env = gym.make("CartPole-v1", render_mode="human") # 打开可视化窗口
state, _ = env.reset()
discrete_state = discretize_state(state, bins)

for _ in range(1000):
    # 直接用Q表选最优动作，不再探索
    action = np.argmax(q_table[discrete_state])
    next_state, reward, done, truncated, _ = env.step(action)
    discrete_state = discretize_state(next_state, bins)
    if done or truncated:
        break

env.close()
print("测试结束！")