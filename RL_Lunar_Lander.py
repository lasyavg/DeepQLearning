# deep Q-learning, sarsa
import random
import time
from collections import deque
from timeit import default_timer as timer

import gym
import numpy as np
from keras import Sequential
from keras.engine.saving import load_model
from keras.layers import Dense, Activation
from keras.losses import huber_loss
from keras.losses import mean_squared_error
from keras.optimizers import Adam
from matplotlib import pyplot as plt


class DQNAgent(object):
    def __init__(self, env,
                 max_replay_memory_size, layer_node_counts,
                 number_of_episodes, number_of_steps,
                 epsilon, epsilon_min, epsilon_decay_rate,
                 mini_batch_size,
                 discount_factor, lr, target_network_update_frequency, update_frequency, no_op_max,
                 loss_function=huber_loss, use_target_network=1):
        # Initialize replay memory D to capacity N
        self.replay_memory_size = max_replay_memory_size
        self.replay_memory = deque(maxlen=self.replay_memory_size)
        # Initialize action-value function Q with random weights
        # Create Neural net model
        self.layer_node_counts = layer_node_counts
        self.lr = lr
        self.loss_function = loss_function
        self.Q = self.create_model()

        # Initialize target action-value function ^Q with weights as Q
        self.target_Q = self.create_model()
        self.target_Q.set_weights(self.Q.get_weights())
        self.env = env
        self.number_of_episodes = number_of_episodes
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay_rate = epsilon_decay_rate
        self.mini_batch_size = mini_batch_size
        self.discount_factor = discount_factor
        self.target_network_update_frequency = target_network_update_frequency
        self.update_frequency = update_frequency
        self.update_weights_counter = 0
        self.number_of_steps = number_of_steps
        self.no_op_max = no_op_max
        self.use_target_network = use_target_network

        self.total_rewards = []
        self.average_rewards = []

    def create_model(self):
        model = Sequential()
        model.add(Dense(self.layer_node_counts[1], input_dim=self.layer_node_counts[0]))
        model.add(Activation('relu'))
        model.add(Dense(self.layer_node_counts[2]))
        model.add(Activation('relu'))
        model.add(Dense(self.layer_node_counts[3]))
        model.add(Activation('linear'))
        # Compile the model
        model.compile(loss=self.loss_function, optimizer=Adam(lr=self.lr))
        return model

    def learn_from_experience(self):
        # replay_memory_buffer size check
        if len(self.replay_memory) < 3 * self.mini_batch_size:
            return

        # Get samples from replay memory
        states, next_states, actions, rewards, completed_runs = [np.array(list(t)) for t in zip(
            *random.sample(self.replay_memory, self.mini_batch_size))]
        states = np.squeeze(states)
        next_states = np.squeeze(next_states)

        # predict on current states
        predicted_values = np.array(self.Q.predict_on_batch(states))
        # Calculate values using Q learning
        next_state_values = self.target_Q.predict_on_batch(next_states)
        max_next_state_values = np.max(next_state_values, axis=1)
        q_values = rewards + self.discount_factor * max_next_state_values * (1 - completed_runs)
        indexes = np.arange(self.mini_batch_size)
        predicted_values[[indexes], [actions]] = q_values

        # Back propagate the error
        self.Q.fit(states, predicted_values, epochs=1, verbose=0)

        if self.update_weights_counter == self.target_network_update_frequency:
            self.update_weights_counter = 0
            self.target_Q.set_weights(self.Q.get_weights())
        else:
            self.update_weights_counter += 1

    def learn_from_experience_no_target_network(self):
        # replay_memory_buffer size check
        if len(self.replay_memory) < 3 * self.mini_batch_size:
            return

        # Get samples from replay memory
        states, next_states, actions, rewards, completed_runs = [np.array(list(t)) for t in zip(
            *random.sample(self.replay_memory, self.mini_batch_size))]
        # print(states.shape)
        states = np.squeeze(states)
        # print(states.shape)
        next_states = np.squeeze(next_states)
        # predict on current states
        predicted_values = np.array(self.Q.predict_on_batch(states))
        # Calculate values using Q learning
        next_state_values = self.Q.predict_on_batch(next_states)
        max_next_state_values = np.max(next_state_values, axis=1)
        q_values = rewards + self.discount_factor * max_next_state_values * (1 - completed_runs)

        indexes = np.arange(self.mini_batch_size)
        predicted_values[[indexes], [actions]] = q_values

        # Back propagate the error
        self.Q.fit(states, predicted_values, epochs=1, verbose=0)

    def solve(self):
        env = self.env
        n = 0
        for each_episode in range(self.number_of_episodes):
            rewards_per_episode = 0
            n += 1
            # Initialize S
            state = np.reshape(env.reset(), [1, self.layer_node_counts[0]])
            # Loop for each step of episode:
            for i in range(self.number_of_steps):
                # Choose A from S using policy derived from Q
                if i > self.no_op_max:
                    if np.random.random() < self.epsilon:
                        action = np.random.randint(env.action_space.n)
                    else:
                        actions = self.Q.predict(state)
                        action = np.argmax(actions[0])
                else:
                    action = 0

                # Execute action and observe reward rt and next state
                next_state, reward, done, info = env.step(action)
                next_state = np.reshape(next_state, [1, self.layer_node_counts[0]])
                rewards_per_episode += reward
                # Store transition in replay memory
                self.replay_memory.append((state, next_state, action, reward, done))
                state = next_state
                if i % self.update_frequency == 0:
                    if self.use_target_network:
                        # print("Using target network")
                        self.learn_from_experience()
                    else:
                        self.learn_from_experience_no_target_network()

                if done:
                    break

            self.total_rewards.append(rewards_per_episode)
            mean_rewards = np.mean(self.total_rewards[-100:])
            self.average_rewards.append(mean_rewards)
            print("Episode: ", n, "Number of steps: ", i, " Reward: ", rewards_per_episode, "Average Reward: ",
                  mean_rewards)
            # If the average rewards for last n episodes > 200 break
            if mean_rewards > 200:
                break

            # For Continuos Training experiment
            # if mean_rewards > 200 and n > 350:
            #     # decrease learning rate, decrease update frequency,
            #     if self.lr > 0.000001:
            #         self.lr = self.lr * 0.1
            #
            #     if self.target_network_update_frequency < 2000:
            #         self.target_network_update_frequency = self.target_network_update_frequency + 64
            #
            #     if self.update_frequency < 128:
            #         self.update_frequency = self.update_frequency + 4
            #
            #     if self.mini_batch_size < 128:
            #         self.mini_batch_size = self.mini_batch_size + 8
            # Decay the epsilon after each episode
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay_rate

    def solve_sarsa(self):
        env = self.env
        n = 0
        for each_episode in range(self.number_of_episodes):
            rewards_per_episode = 0
            n += 1
            # Initialize S
            state = np.reshape(env.reset(), [1, self.layer_node_counts[0]])
            # Choose an action
            if np.random.random() < self.epsilon:
                action = np.random.randint(env.action_space.n)
            else:
                actions = self.Q.predict(state)
                action = np.argmax(actions[0])

            # Loop for each step of episode:
            for i in range(self.number_of_steps):
                # Choose A from S using policy derived from Q
                next_state, reward, done, info = env.step(action)
                next_state = np.reshape(next_state, [1, self.layer_node_counts[0]])
                rewards_per_episode += reward
                # Choose next action for next state
                if np.random.random() < self.epsilon:
                    next_action = np.random.randint(env.action_space.n)
                else:
                    actions = self.Q.predict(next_state)
                    next_action = np.argmax(actions[0])
                # Update Q values
                next_state_values = self.Q.predict(next_state)
                # print(next_state_values)
                chosen_next_state_values = np.array(next_state_values[0][next_action])
                # print(chosen_next_state_values)
                q_values = reward + self.discount_factor * chosen_next_state_values * (1 - done)

                predicted_values = self.Q.predict(state)
                predicted_values[[0], [action]] = q_values

                # Back propagate the error
                self.Q.fit(state, predicted_values, epochs=1, verbose=0)

                state = next_state
                action = next_action

                if done:
                    break

            self.total_rewards.append(rewards_per_episode)
            mean_rewards = np.mean(self.total_rewards[-100:])
            self.average_rewards.append(mean_rewards)
            print("Episode: ", n, "Number of steps: ", i, " Reward: ", rewards_per_episode, "Average Reward: ",
                  mean_rewards)
            # If the average rewards for last n episodes > 170 break
            if mean_rewards > 170:
                break

            # Decay the epsilon after each episode
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay_rate

    def save(self, name):
        self.Q.save(name)


# Tests
def test_model(trained_model, number_of_episodes_to_test, number_of_steps):
    trained_model = load_model(trained_model)
    total_rewards = []
    env = gym.make("LunarLander-v2")
    print("Test started: ")

    for test_episode in range(number_of_episodes_to_test):
        current_state = env.reset()
        num_observation_space = env.observation_space.shape[0]
        current_state = np.reshape(current_state, [1, num_observation_space])
        reward_for_episode = 0
        for step in range(number_of_steps):
            # env.render()
            selected_action = np.argmax(trained_model.predict(current_state)[0])
            new_state, reward, done, info = env.step(selected_action)
            new_state = np.reshape(new_state, [1, num_observation_space])
            current_state = new_state
            reward_for_episode += reward
            if done:
                break
        total_rewards.append(reward_for_episode)
        print(test_episode, "\t: Episode || Reward: ", reward_for_episode)

    print("Average reward: ", np.mean(total_rewards))

    return total_rewards


def test_different_discount_factors():
    discount_factors = [0.99, 0.9, 0.5, 0.1]
    discount_factors = [0.99, 0.999, 0.98, 0.97, 0.95]

    rewards = []
    avg_rewards = []
    time_taken = []
    for each_discount_value in discount_factors:
        env = gym.make('LunarLander-v2')
        # set seeds
        env.seed(1234)
        np.random.seed(1234)

        max_replay_memory_size = 50000
        layer_node_counts = [env.observation_space.shape[0], 512, 256, env.action_space.n]
        number_of_episodes = 1200
        number_of_steps = 1000

        epsilon = 1.0
        epsilon_min = 0.005
        epsilon_decay_rate = 0.99

        mini_batch_size = 32
        discount_factor = each_discount_value
        lr = 0.001

        target_network_update_frequency = 128
        update_frequency = 4
        no_op_max = 15

        agent = DQNAgent(env,
                         max_replay_memory_size, layer_node_counts,
                         number_of_episodes, number_of_steps,
                         epsilon, epsilon_min, epsilon_decay_rate,
                         mini_batch_size,
                         discount_factor, lr, target_network_update_frequency, update_frequency, no_op_max)

        # Train the model
        start = timer()
        agent.solve()
        end = timer()
        time_taken.append(end - start)
        print("Time taken for training: ", end - start)

        # Save the model for further testing
        model_name = "trained_ll_dqn_model_" + time.strftime("%Y%m%d-%H%M%S") + ".h5"
        agent.save(model_name)
        rewards.append(agent.total_rewards)

    print(rewards)
    print(avg_rewards)
    plot_avg_values('Episodes', 'Average Rewards for last 100 episodes',
                    'Average rewards for different values of discount factor', avg_rewards, discount_factors,
                    time_taken)


def test_different_batch_sizes():
    batch_sizes = [16, 32, 64, 128]

    rewards = []
    avg_rewards = []
    time_taken = []
    for each_batch_size in batch_sizes:
        env = gym.make('LunarLander-v2')
        # set seeds
        env.seed(1234)
        np.random.seed(1234)

        max_replay_memory_size = 50000
        layer_node_counts = [env.observation_space.shape[0], 512, 256, env.action_space.n]
        number_of_episodes = 1200
        number_of_steps = 1000

        epsilon = 1.0
        epsilon_min = 0.005
        epsilon_decay_rate = 0.99

        mini_batch_size = each_batch_size
        discount_factor = 0.99
        lr = 0.001

        target_network_update_frequency = 128
        update_frequency = 4
        no_op_max = 15

        agent = DQNAgent(env,
                         max_replay_memory_size, layer_node_counts,
                         number_of_episodes, number_of_steps,
                         epsilon, epsilon_min, epsilon_decay_rate,
                         mini_batch_size,
                         discount_factor, lr, target_network_update_frequency, update_frequency, no_op_max)

        # Train the model
        start = timer()
        agent.solve()
        end = timer()
        print("Time taken for training: ", end - start)
        time_taken.append(end - start)

        # Save the model for testing
        model_name = "trained_ll_dqn_model_" + time.strftime("%Y%m%d-%H%M%S") + ".h5"
        agent.save(model_name)
        rewards.append(agent.total_rewards)
        avg_rewards.append(agent.average_rewards)

    print(rewards)
    print(avg_rewards)
    plot_avg_values('Episodes', 'Average Rewards for last 100 episodes',
                    'Average rewards for different values of batch sizes and Execution times', avg_rewards, batch_sizes,
                    time_taken)


def test_different_loss_functions():
    loss_functions = [mean_squared_error, huber_loss]
    loss_functions_labels = ['mean_squared_error', 'huber_loss']

    rewards = []
    avg_rewards = []
    time_taken = []
    for each_loss_function in loss_functions:
        env = gym.make('LunarLander-v2')
        # set seeds
        env.seed(1234)
        np.random.seed(1234)

        max_replay_memory_size = 50000
        layer_node_counts = [env.observation_space.shape[0], 512, 256, env.action_space.n]
        number_of_episodes = 1200
        number_of_steps = 1000

        epsilon = 1.0
        epsilon_min = 0.005
        epsilon_decay_rate = 0.99

        mini_batch_size = 32
        discount_factor = 0.99
        lr = 0.001

        target_network_update_frequency = 128
        update_frequency = 4
        no_op_max = 15

        agent = DQNAgent(env,
                         max_replay_memory_size, layer_node_counts,
                         number_of_episodes, number_of_steps,
                         epsilon, epsilon_min, epsilon_decay_rate,
                         mini_batch_size,
                         discount_factor, lr, target_network_update_frequency, update_frequency, no_op_max,
                         each_loss_function)

        # Train the model
        start = timer()
        agent.solve()
        end = timer()
        time_taken.append(end - start)
        print("Time taken for training: ", end - start)

        # Save the model for testing
        model_name = "trained_ll_dqn_model_" + time.strftime("%Y%m%d-%H%M%S") + ".h5"
        agent.save(model_name)
        rewards.append(agent.total_rewards)
        avg_rewards.append(agent.average_rewards)

    print(rewards)
    print(avg_rewards)
    plot_avg_values('Episodes', 'Average Rewards for last 100 episodes',
                    'Average rewards for different values of loss function', avg_rewards, loss_functions_labels,
                    time_taken)


def test_different_learning_rates():
    learning_rates = [0.001, 0.0001, 0.01, 0.1]
    avg_rewards = []
    rewards = []
    time_taken = []
    for each_learning_rate in learning_rates:
        env = gym.make('LunarLander-v2')
        # set seeds
        env.seed(1234)
        np.random.seed(1234)

        max_replay_memory_size = 50000
        layer_node_counts = [env.observation_space.shape[0], 512, 256, env.action_space.n]
        number_of_episodes = 1200
        number_of_steps = 1000

        epsilon = 1.0
        epsilon_min = 0.005
        epsilon_decay_rate = 0.99

        mini_batch_size = 32
        discount_factor = 0.99
        lr = each_learning_rate

        target_network_update_frequency = 128
        update_frequency = 4
        no_op_max = 15

        agent = DQNAgent(env,
                         max_replay_memory_size, layer_node_counts,
                         number_of_episodes, number_of_steps,
                         epsilon, epsilon_min, epsilon_decay_rate,
                         mini_batch_size,
                         discount_factor, lr, target_network_update_frequency, update_frequency, no_op_max)

        # Train the model
        start = timer()
        agent.solve()
        end = timer()
        time_t = end - start
        time_taken.append(time_t)
        print("Time taken for training: ", time_t)

        # Save the model for testing
        model_name = "trained_ll_dqn_model_" + time.strftime("%Y%m%d-%H%M%S") + ".h5"
        agent.save(model_name)
        rewards.append(agent.total_rewards)
        avg_rewards.append(agent.average_rewards)

    plt.show()
    print("test_different_learning_rates")
    print(rewards)
    print(avg_rewards)
    plot_avg_values('Episodes', 'Average Rewards for last 100 episodes',
                    'Average rewards for different values of learning rate', avg_rewards, learning_rates,
                    time_taken)


def test_different_target_network_update_frequencies():
    target_network_update_frequencies = [16, 32, 64, 72, 128]
    avg_rewards = []
    rewards = []
    time_taken = []
    for each_target_network_update_frequency in target_network_update_frequencies:
        env = gym.make('LunarLander-v2')
        # set seeds
        env.seed(1234)
        np.random.seed(1234)

        max_replay_memory_size = 50000
        layer_node_counts = [env.observation_space.shape[0], 512, 256, env.action_space.n]
        number_of_episodes = 1200
        number_of_steps = 1000

        epsilon = 1.0
        epsilon_min = 0.005
        epsilon_decay_rate = 0.99

        mini_batch_size = 32
        discount_factor = 0.99
        lr = 0.001

        target_network_update_frequency = each_target_network_update_frequency
        update_frequency = 4
        no_op_max = 15

        agent = DQNAgent(env,
                         max_replay_memory_size, layer_node_counts,
                         number_of_episodes, number_of_steps,
                         epsilon, epsilon_min, epsilon_decay_rate,
                         mini_batch_size,
                         discount_factor, lr, target_network_update_frequency, update_frequency, no_op_max)

        # Train the model
        start = timer()
        agent.solve()
        end = timer()
        time_t = end - start
        time_taken.append(time_t)
        print("Time taken for training: ", time_t)

        # Save the model for testing
        model_name = "trained_ll_dqn_model_" + time.strftime("%Y%m%d-%H%M%S") + ".h5"
        agent.save(model_name)
        rewards.append(agent.total_rewards)
        avg_rewards.append(agent.average_rewards)

    print("test_different_target_network_update_frequencies")
    print(rewards)
    print(avg_rewards)
    plot_avg_values('Episodes', 'Average Rewards for last 100 episodes',
                    'Average rewards for different values of target network update frequency', avg_rewards,
                    target_network_update_frequencies,
                    time_taken)


def test_different_update_frequencies():
    update_frequencies = [1, 2, 4, 8, 10]
    avg_rewards = []
    rewards = []
    time_taken = []
    for each_update_frequency in update_frequencies:
        env = gym.make('LunarLander-v2')
        # set seeds
        env.seed(1234)
        np.random.seed(1234)

        max_replay_memory_size = 50000
        layer_node_counts = [env.observation_space.shape[0], 512, 256, env.action_space.n]
        number_of_episodes = 1200
        number_of_steps = 1000

        epsilon = 1.0
        epsilon_min = 0.005
        epsilon_decay_rate = 0.99

        mini_batch_size = 32
        discount_factor = 0.99
        lr = 0.001

        target_network_update_frequency = 128
        update_frequency = each_update_frequency
        no_op_max = 15

        agent = DQNAgent(env,
                         max_replay_memory_size, layer_node_counts,
                         number_of_episodes, number_of_steps,
                         epsilon, epsilon_min, epsilon_decay_rate,
                         mini_batch_size,
                         discount_factor, lr, target_network_update_frequency, update_frequency, no_op_max)

        # Train the model
        start = timer()
        agent.solve()
        end = timer()
        time_t = end - start
        time_taken.append(time_t)
        print("Time taken for training: ", time_t)

        # Save the model for testing
        model_name = "trained_ll_dqn_model_" + time.strftime("%Y%m%d-%H%M%S") + ".h5"
        agent.save(model_name)
        rewards.append(agent.total_rewards)
        avg_rewards.append(agent.average_rewards)

    print("test_different_update_frequencies")
    print(rewards)
    print(avg_rewards)
    plot_avg_values('Episodes', 'Average Rewards for last 100 episodes',
                    'Average rewards for different values of update frequency', avg_rewards,
                    update_frequencies,
                    time_taken)


def test_networks():
    target_network = [True, False]
    avg_rewards = []
    rewards = []
    time_taken = []
    for each_network in target_network:
        env = gym.make('LunarLander-v2')
        # set seeds
        env.seed(1234)
        np.random.seed(1234)

        max_replay_memory_size = 50000
        layer_node_counts = [env.observation_space.shape[0], 512, 256, env.action_space.n]
        number_of_episodes = 1200
        number_of_steps = 1000

        epsilon = 1.0
        epsilon_min = 0.005
        epsilon_decay_rate = 0.99

        mini_batch_size = 32
        discount_factor = 0.99
        lr = 0.001

        target_network_update_frequency = 128
        update_frequency = 4
        no_op_max = 15

        agent = DQNAgent(env,
                         max_replay_memory_size, layer_node_counts,
                         number_of_episodes, number_of_steps,
                         epsilon, epsilon_min, epsilon_decay_rate,
                         mini_batch_size,
                         discount_factor, lr, target_network_update_frequency, update_frequency, no_op_max,
                         use_target_network=each_network)

        # Train the model
        start = timer()
        agent.solve()
        end = timer()
        time_t = end - start
        time_taken.append(time_t)
        print("Time taken for training: ", time_t)

        # Save the model for testing
        model_name = "trained_ll_dqn_model_" + time.strftime("%Y%m%d-%H%M%S") + ".h5"
        agent.save(model_name)
        rewards.append(agent.total_rewards)
        avg_rewards.append(agent.average_rewards)

    print("test_with and without target network")
    print(rewards)
    print(avg_rewards)
    plot_avg_values('Episodes', 'Average Rewards for last 100 episodes',
                    'Average rewards with target network and without target network', avg_rewards,
                    target_network,
                    time_taken)


def test_layer_sizes():
    avg_rewards = []
    rewards = []
    time_taken = []

    layer_node_counts = [[8, 16, 8, 4],
                         [8, 32, 16, 4],
                         [8, 64, 32, 4],
                         [8, 128, 64, 4],
                         [8, 256, 112, 4],
                         [8, 512, 256, 4]
                         ]
    layer_node_labels = ['hidden_16_8', 'hidden_32_16', 'hidden_64_32', 'hidden_128_64', 'hidden_256_112',
                         'hidden_512_256']

    for layer_node_count in layer_node_counts:
        env = gym.make('LunarLander-v2')
        # set seeds
        env.seed(1234)
        np.random.seed(1234)

        max_replay_memory_size = 50000
        layer_node_counts = layer_node_count
        number_of_episodes = 1200
        number_of_steps = 1000

        epsilon = 1.0
        epsilon_min = 0.005
        epsilon_decay_rate = 0.99

        mini_batch_size = 32
        discount_factor = 0.99
        lr = 0.001

        target_network_update_frequency = 128
        update_frequency = 4
        no_op_max = 15

        agent = DQNAgent(env,
                         max_replay_memory_size, layer_node_counts,
                         number_of_episodes, number_of_steps,
                         epsilon, epsilon_min, epsilon_decay_rate,
                         mini_batch_size,
                         discount_factor, lr, target_network_update_frequency, update_frequency, no_op_max)

        # Train the model
        start = timer()
        agent.solve()
        end = timer()
        time_t = end - start
        time_taken.append(time_t)
        print("Time taken for training: ", time_t)

        # Save the model for testing
        model_name = "trained_ll_dqn_model_" + time.strftime("%Y%m%d-%H%M%S") + ".h5"
        agent.save(model_name)
        rewards.append(agent.total_rewards)
        avg_rewards.append(agent.average_rewards)

    plt.show()
    print("test different layer node counts")
    print(rewards)
    print(avg_rewards)
    plot_avg_values('Episodes', 'Average Rewards for last 100 episodes',
                    'Average rewards for different values of neural network layers', avg_rewards,
                    layer_node_labels,
                    time_taken)


def test_epsilon_decay():
    avg_rewards = []
    rewards = []
    time_taken = []

    epsilon_decays = [0.99, 0.9, 0.7, 0.5, 1]

    for epsilon_decay_rate in epsilon_decays:
        env = gym.make('LunarLander-v2')
        # set seeds
        env.seed(1234)
        np.random.seed(1234)

        max_replay_memory_size = 50000
        layer_node_counts = [env.observation_space.shape[0], 512, 256, env.action_space.n]
        number_of_episodes = 1200
        number_of_steps = 1000

        epsilon = 1.0
        epsilon_min = 0.005

        mini_batch_size = 32
        discount_factor = 0.99
        lr = 0.001

        target_network_update_frequency = 128
        update_frequency = 4
        no_op_max = 15

        agent = DQNAgent(env,
                         max_replay_memory_size, layer_node_counts,
                         number_of_episodes, number_of_steps,
                         epsilon, epsilon_min, epsilon_decay_rate,
                         mini_batch_size,
                         discount_factor, lr, target_network_update_frequency, update_frequency, no_op_max)

        # Train the model
        start = timer()
        agent.solve()
        end = timer()
        time_t = end - start
        time_taken.append(time_t)
        print("Time taken for training: ", time_t)

        # Save the model for testing
        model_name = "trained_ll_dqn_model_" + time.strftime("%Y%m%d-%H%M%S") + ".h5"
        agent.save(model_name)
        rewards.append(agent.total_rewards)
        avg_rewards.append(agent.average_rewards)

    print("test_with and without target network")
    print(rewards)
    print(avg_rewards)
    plot_avg_values('Episodes', 'Average Rewards for last 100 episodes',
                    'Average rewards for different epsilon decay rates', avg_rewards,
                    epsilon_decays,
                    time_taken)


def test_sarsa():
    env = gym.make('LunarLander-v2')
    # set seeds
    env.seed(1234)
    np.random.seed(1234)

    max_replay_memory_size = 50000
    layer_node_counts = [env.observation_space.shape[0], 512, 256, env.action_space.n]
    number_of_episodes = 1200
    number_of_steps = 1000

    epsilon = 1
    epsilon_min = 0.005
    epsilon_decay_rate = 0.99

    mini_batch_size = 32
    discount_factor = 0.99
    lr = 0.001

    target_network_update_frequency = 128
    update_frequency = 4
    no_op_max = 15

    agent = DQNAgent(env,
                     max_replay_memory_size, layer_node_counts,
                     number_of_episodes, number_of_steps,
                     epsilon, epsilon_min, epsilon_decay_rate,
                     mini_batch_size,
                     discount_factor, lr, target_network_update_frequency, update_frequency, no_op_max)

    # Train the model
    start = timer()
    # Call Sarsa
    agent.solve_sarsa()
    end = timer()
    print("Time taken for training: ", end - start)
    print(agent.total_rewards)
    print(agent.average_rewards)

    # Save the model for testing
    model_name = "trained_ll_dqn_model_" + time.strftime("%Y%m%d-%H%M%S") + ".h5"
    agent.save(model_name)
    plot_training_rewards(agent.total_rewards, title='Rewards per episode during training(Sarsa)')

    start = timer()
    test_rewards = test_model(model_name, 100, 1000)
    end = timer()
    print("Time taken for testing: ", end - start)
    plot_test_rewards(test_rewards, title='Rewards per episode during testing(Sarsa)')
    print(np.mean(test_rewards))
    print("Testing Complete")
    return model_name


def test_dqn():
    env = gym.make('LunarLander-v2')
    # set seeds
    env.seed(1234)
    np.random.seed(1234)

    max_replay_memory_size = 50000
    layer_node_counts = [env.observation_space.shape[0], 512, 256, env.action_space.n]
    number_of_episodes = 1200
    number_of_steps = 1000

    epsilon = 1
    epsilon_min = 0.005
    epsilon_decay_rate = 0.99

    mini_batch_size = 32
    discount_factor = 0.99
    lr = 0.001

    target_network_update_frequency = 128
    update_frequency = 4
    no_op_max = 15

    agent = DQNAgent(env,
                     max_replay_memory_size, layer_node_counts,
                     number_of_episodes, number_of_steps,
                     epsilon, epsilon_min, epsilon_decay_rate,
                     mini_batch_size,
                     discount_factor, lr, target_network_update_frequency, update_frequency, no_op_max)

    # Train the model
    start = timer()
    agent.solve()
    end = timer()
    print("Time taken for training: ", end - start)
    print(agent.total_rewards)
    print(agent.average_rewards)

    # Save the model for testing
    model_name = "trained_ll_dqn_model_" + time.strftime("%Y%m%d-%H%M%S") + ".h5"
    agent.save(model_name)
    # Test the model
    plot_training_rewards(agent.total_rewards)
    start = timer()
    test_rewards = test_model(model_name, 100, 1000)
    end = timer()
    print("Time taken for testing: ", end - start)
    plot_test_rewards(test_rewards)
    print(np.mean(test_rewards))
    print("Testing Complete")
    return model_name


def test_dqn_and_sarsa():
    dqn_model = test_dqn()
    sarsa_model = test_sarsa()
    dqn_rewards = test_model(dqn_model, 1000, 1000)
    sarsa_rewards = test_model(sarsa_model, 1000, 1000)
    avg_rewards = [dqn_rewards, sarsa_rewards]
    result = []
    for each_list in avg_rewards:
        values = each_list
        values.reverse()
        avg_val = []
        for i in range(len(values)):
            if i + 100 < len(values):
                sub_val = values[i: i + 100]
                avg_val.append(np.mean(sub_val))
            else:
                sub_val = values[i: len(values)]
                avg_val.append(np.mean(sub_val))

        avg_val.reverse()
        result.append(avg_val)

    plt.plot(np.arange(1000), result[0], label="DQN")
    plt.plot(np.arange(1000), result[1], label="SARSA")
    plt.title('Average Rewards during testing(SARSA AND DQN)')
    plt.xlabel('Episodes ')
    plt.ylabel('Average Rewards for last 100 episodes')
    plt.legend()
    plt.show()


def plot_training_rewards(total_rewards, title='Rewards per episode during training(DQN)'):
    plt.plot(np.arange(len(total_rewards)), total_rewards)
    plt.xlabel('Episodes ')
    plt.ylabel('Rewards')
    plt.title(title)
    plt.show()


def plot_test_rewards(total_rewards, title='Rewards per episode during testing(DQN)'):
    plt.plot(np.arange(len(total_rewards)), total_rewards)
    plt.xlabel('Episodes ')
    plt.ylabel('Rewards')
    plt.title(title)
    plt.show()


def plot_avg_values(x_label, y_label, title, y_values, labels, time_taken):
    for i, each_label in enumerate(labels):
        plt.plot(np.arange(len(y_values[i])), y_values[i], label=labels[i])
        plt.annotate(str(round(time_taken[i])) + "s",
                     (len(y_values[i]), y_values[i][-1]),
                     textcoords="offset points",
                     xytext=(5, 3),
                     ha='center')
    plt.legend(loc='best')
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.show()


if __name__ == '__main__':
    test_dqn()
    test_sarsa()
    # test_different_discount_factors()
    # test_different_batch_sizes()
    # test_different_loss_functions()
    # test_different_learning_rates()
    # test_different_target_network_update_frequencies()
    # test_different_update_frequencies()
    # test_layer_sizes()
    # test_epsilon_decay()
    # test_networks()
