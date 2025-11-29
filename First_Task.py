import numpy as np


numbers_list = [1, 2, 6, 12, 21]


numbers_array = np.array(numbers_list)


mean_value = np.mean(numbers_array)
max_value = np.max(numbers_array)
sum_value = np.sum(numbers_array)


print("NUmber List:", numbers_list)
print("Array List:", numbers_array)
print("Mean:", mean_value)
print("Maximum Value:", max_value)
print("Sum:", sum_value)