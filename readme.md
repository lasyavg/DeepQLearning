# Solve Lunar Lander
This project implements and trains an agent to successfully land the ‘Lunar Lander’ in OpenAI gym’s LunarLander-v2 environment by using 
Deep Q-Network agent and Sarsa Reinforcement Learning methods. 

## Installation
Use the package manager pip to install NumPy, MatPlotLib, Keras and Gym libraries
```bash
pip install numpy
pip install matplotlib
pip install gym
pip install keras
```

## Usage
To generate models for DQN and Sarsa, and test for 100 episodes
```python
python  RL_Lunar_Lander.py
```
To test individual hyperparameters, please remove the comments for below method calls
```python
    # test_different_discount_factors()
    # test_different_batch_sizes()
    # test_different_loss_functions()
    # test_different_learning_rates()
    # test_different_target_network_update_frequencies()
    # test_different_update_frequencies()
    # test_layer_sizes()
    # test_epsilon_decay()
    # test_networks()
```