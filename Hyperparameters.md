# **Hyperparameters in PyDeepFlow**

Configuring hyperparameters allows you to fine-tune the model’s performance. Below is a list of the important hyperparameters and their significance.

### 1. **Hidden Layers**:
- **Description**: Specifies the number of neurons in each hidden layer.
- **Example**:
  ```python
  hidden_layers=[64, 32]  # Two hidden layers with 64 and 32 neurons respectively.
  ```

### 2. **Activation Functions**:
- **Supported Activations**: `relu`, `sigmoid`, `tanh`, `leaky_relu`, `softmax`.
- **Example**:
  ```python
  activations=['relu', 'sigmoid']
  ```

### 3. **Loss Functions**:
- **Supported Losses**: `binary_crossentropy`, `categorical_crossentropy`, `mse`, `hinge`, `huber`.
- **Example**:
  ```python
  loss='categorical_crossentropy'
  ```

### 4. **Learning Rate**:
- **Description**: Controls the step size for each update during training.
- **Example**:
  ```python
  learning_rate=0.001
  ```

### 5. **Epochs**:
- **Description**: Number of iterations over the entire dataset during training.
- **Example**:
  ```python
  epochs=50
  ```

### 6. **Learning Rate Scheduler**:
- **Description**: Adjusts the learning rate during training. You can specify schedules such as step decay, exponential decay, etc.
- **Example**:
  ```python
  scheduler = LearningRateScheduler(lr_type='exponential_decay', initial_lr=0.001, decay_rate=0.9)
  ```
