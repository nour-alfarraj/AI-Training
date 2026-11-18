import numpy as np
import pandas as pd
import time

data = pd. read_csv("Iris.csv")
print(data.head())
print(data.columns)

num_data = data[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']].to_numpy()  #numeric columns
print(num_data.shape)


# Statistics
print("Min:", num_data.min(axis=0))
print("Max:", num_data.max(axis=0))
print("Mean:", num_data.mean(axis=0))
print("Std:", num_data.std(axis=0))


# Slicing
print(num_data[:10])# First 10 flowers
print(num_data[:10, :2])# First 10 flowers, only Sepal Length and Sepal Width
print(num_data[:, 2])# All flowers, only Petal Length
print(num_data[-5:])# Last 5 flowers
#print(num_data[:, 2]) prints all 150 values, making your terminal very long.


# Reshaping
#100 rows × 6 columns
reshaped = num_data.reshape(100, 6)
print("100 x 6:", reshaped.shape)
# (100, 6)

reshaped = num_data.reshape(-1, 6)
print("-1, 6:", reshaped.shape)
# (100, 6)

# -1 = NumPy calculates the dimension

# Transposing
transposed = num_data.T  # .T swaps rows and columns -- from (150, 4) to (4, 150)
print("Transposed:", transposed.shape)


# Broadcasting
# NumPy applies [1, 2, 3, 4] to every row.

values = np.array([1, 2, 3, 4])
result = num_data + values
print(result[:5])

# Logical operations
result = num_data > 5
print(result[:5])

#/////////////////////////////////////////////////////////////

# Create data
numbers = list(range(1000000))
numpy_numbers = np.array(numbers)


#Lists to store the time from each test
python_times = []
numpy_times = []


for i in range(10):

    # Python
    start = time.time()
    result_python = [x + 1 for x in numbers]
    end = time.time()
    python_times.append(end - start)

    # NumPy
    start = time.time()
    result_numpy = numpy_numbers + 1
    end = time.time()
    numpy_times.append(end - start)


#Calculate the average time
print("Python mean:", np.mean(python_times))
print("NumPy mean:", np.mean(numpy_times))

#Calculate how much the times vary
print("Python std:", np.std(python_times))
print("NumPy std:", np.std(numpy_times))

#Compare the average times
print("NumPy is:", np.mean(python_times) / np.mean(numpy_times),
      "times faster")
