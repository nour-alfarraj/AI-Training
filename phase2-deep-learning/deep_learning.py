import tensorflow as tf
import torch


# See NOTES.md for the theory: computation graphs, backpropagation,
# and what a deep learning framework handles for you.


# 2.---------------- TensorFlow ----------------

# Create a tensor

values = [1.0, 2.0, 3.0, 4.0]

tensor = tf.constant(values)
# Convert a list into a TensorFlow tensor.
# A tensor is data organized in a way that a deep learning framework can understand and process.

print("Tensor:", tensor)


# Mathematical Operations (applied element-wise, e.g. [1,2,3,4] + 2 -> [3,4,5,6])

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
# Start at an initial x and step it toward the minimum, using the
# gradient for direction and the learning rate for step size.

x = 0

learning_rate = 0.1  # Controls the step size in each iteration.
iterations = 20  # Number of iterations

for i in range(iterations):

    gradient = 2 * x - 12  # Derivative of f(x) = x^2 - 12x + 36

    x = x - learning_rate * gradient


print("Minimum x:", x)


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

    x.grad.zero_()  # PyTorch accumulates gradients by default -- must reset each iteration

print("Minimum x:", x.item())