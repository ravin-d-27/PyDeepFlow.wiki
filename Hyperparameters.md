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

### 7. **L2 Regularization**:
- **Description**: Adds a penalty equal to the square of the magnitude of the weights to prevent overfitting.
- **Example**:
  ```python
  l2_lambda=0.01  # Strength of the regularization.
  ```

### 8. **Dropout Rate**:
- **Description**: Randomly sets a fraction of neurons to zero during training to prevent overfitting.
- **Example**:
  ```python
  dropout_rate=0.5  # Dropout rate of 50%.
  ```

### 9. **Batch Normalization**:
- **Description**: Normalizes layer inputs to stabilize training and allow higher learning rates.
- **Example**:
  ```python
  use_batch_norm=True  # Enables batch normalization for all hidden layers.
  ```

### 10. **Gradient Clipping**:
- **Description**: Clips gradients during backpropagation to prevent exploding gradients.
- **Example**:
  ```python
  clipping_threshold=1.0  # Maximum gradient norm.
  ```

### Example Code
To train a model with these configurations, here’s a quick example setup:

```python
from pydeepflow.model import Multi_Layer_ANN
from pydeepflow.schedulers import LearningRateScheduler

# Sample Data
X_train = np.random.rand(100, 20)  # Example features
Y_train = np.random.randint(0, 2, size=(100, 1))  # Example binary labels

# Initialize model
model = Multi_Layer_ANN(
    X_train=X_train, 
    Y_train=Y_train,
    hidden_layers=[64, 32],
    activations=['relu', 'sigmoid'],
    loss='binary_crossentropy',
    use_gpu=False,
    l2_lambda=0.01,
    dropout_rate=0.5,
    use_batch_norm=True
)

# Learning rate scheduler
scheduler = LearningRateScheduler(lr_type='exponential_decay', initial_lr=0.001, decay_rate=0.9)

# Train model
model.fit(
    epochs=50,
    learning_rate=0.001,
    lr_scheduler=scheduler,
    clipping_threshold=1.0,
    verbose=True
)
```
