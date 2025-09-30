# test_ai.py
# This script just checks that PyTorch and TensorFlow installed correctly.

# 1. Import the libraries
import torch
import tensorflow as tf

# 2. Print their versions
print("PyTorch version:", torch.__version__)
print("TensorFlow version:", tf.__version__)

# 3. Create a random PyTorch tensor (2 rows x 3 columns)
x = torch.rand(2, 3)
print("\nRandom PyTorch tensor:\n", x)

# 4. Create a random TensorFlow tensor (2 rows x 3 columns)
y = tf.random.uniform((2, 3))
print("\nRandom TensorFlow tensor:\n", y)
