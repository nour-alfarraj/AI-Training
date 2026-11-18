import tensorflow as tf
import torch


# 1.---------------- Theory ----------------

"""
Computation Graph:

A computation graph shows the steps and mathematical operations in a neural network.
It shows how the input moves through the network to make a prediction and calculate the loss.
During backpropagation, it helps calculate the gradients for the weights.
"""

"""
Backpropagation:

Backpropagation is the process of calculating how much each weight affected the loss.
It starts from the loss and moves backward through the network.
It calculates the gradients, which are then used by gradient descent to update the weights.
"""

"""
Deep Learning Framework:

A deep learning framework provides tools to build and train neural networks.
It handles tensors, mathematical operations, automatic differentiation,
gradient calculation, and GPU or CPU execution.

Without a framework, we would need to implement tensor operations,
the forward pass, gradient calculation using backpropagation,
and parameter updates ourselves.
"""


# 2.---------------- TensorFlow ----------------

# Create a tensor

values = [1.0, 2.0, 3.0, 4.0]

tensor = tf.constant(values)
# Convert a list into a TensorFlow tensor.
# A tensor is data organized in a way that a deep learning framework can understand and process.

print("Tensor:", tensor)


# Mathematical Operations

"""
tensor + 2

The operation is applied to each element.

For example:
[1, 2, 3, 4] + 2
→ [3, 4, 5, 6]
"""

addition = tensor + 2
print("Addition:", addition)

subtraction = tensor - 1
print("Subtraction:", subtraction)

multiplication = tensor * 2
print("Multiplication:", multiplication)

division = tensor / 2
print("Division:", division)


# 3.---------------- PyTorch ----------------

# Create a tensor

values = [1.0, 2.0, 3.0, 4.0]

tensor = torch.tensor(values)

print("Tensor:", tensor)


# Mathematical Operations

addition = tensor + 2
print("Addition:", addition)

subtraction = tensor - 1
print("Subtraction:", subtraction)

multiplication = tensor * 2
print("Multiplication:", multiplication)

division = tensor / 2
print("Division:", division)


# 4.---------------- Gradient Descent - By Hand ----------------

"""
Gradient Descent:

We start with an initial value for x and update it step by step.
The gradient tells us which direction to move.
We use the learning rate to control the size of each step.
We repeat this until x gets close to the minimum of the function.
"""

x = 0

learning_rate = 0.1  # Controls the step size in each iteration.
iterations = 20  # Number of iterations

for i in range(iterations):

    gradient = 2 * x - 12  # Derivative of f(x) = x^2 - 12x + 36

    x = x - learning_rate * gradient


print("Minimum x:", x)


"""
Initial x
   ↓
Calculate gradient
   ↓
Update x
   ↓
Repeat
   ↓
x gets closer to 6
"""


# 5.---------------- Gradient Descent - TensorFlow ----------------

# Initial Value

x = tf.Variable(0.0)
# Allows TensorFlow to track this variable, calculate gradients for operations involving it,
# and update its value during optimization.

learning_rate = 0.1
iterations = 20


# Gradient Descent

for i in range(iterations):

    # Calculate the function

    with tf.GradientTape() as tape:
        y = x**2 - 12*x + 36

    # Calculate the gradient

    gradient = tape.gradient(y, x)  # Calculate the derivative of y with respect to x.

    # Update x

    x.assign(x - learning_rate * gradient)  # Update x using the gradient.


print("Minimum x:", x.numpy())


"""
Function
   ↓
GradientTape records the operations
   ↓
TensorFlow calculates the gradient
   ↓
Update x
   ↓
Repeat 20 times
   ↓
x ≈ 6
"""


# 6.---------------- Gradient Descent - PyTorch ----------------

x = torch.tensor(0.0, requires_grad=True)
# Tracks operations involving this variable so that its gradient can be calculated.

learning_rate = 0.1
iterations = 20


# Gradient Descent

for i in range(iterations):

    # Calculate the function

    y = x**2 - 12*x + 36

    # Calculate the gradient

    y.backward()

    # Update x

    with torch.no_grad():  # Update x without tracking the update operation.
        x -= learning_rate * x.grad

    # Reset the gradient

    x.grad.zero_()

"""
In PyTorch, gradients accumulate by default when calculated using backward().
Therefore, we reset them after the update so that the previous gradient
does not accumulate with the gradient from the next iteration.
"""

print("Minimum x:", x.item())


"""
Function
   ↓
Calculate the gradient
   ↓
Update x
   ↓
Repeat
   ↓
x ≈ 6
"""


# 7.---------------- Compare Results and Notes ----------------

# By Hand     → 5.9308247
# TensorFlow  → 5.9308248
# PyTorch     → 5.9308248