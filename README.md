# Neural Network from Scratch in C++

A complete C++ implementation of a simple feedforward neural network trained on the MNIST dataset (handwritten digits).  
This project showcases custom implementations of **matrix operations**, **neural network architecture**, and **data parsing**, all built from the ground up using modern C++.

---

## 🚀 Features

- **Matrix Library (`matrix.h`)**
  - Operator overloading for `+`, `-`, `*`, and `=`
  - Randomized matrix initialization (He and Xavier)
  - Transpose and element-wise operations
  - Identity matrix and flattening support
  - Exception handling via `MatrixException`

- **Neural Network Core (`neural_network.h`)**
  - Three-layer fully connected architecture
  - Forward propagation and training (`fit`)
  - Custom loss computation and accuracy functions
  - Lightweight and dependency-free

- **MNIST Data Loader**
  - Reads CSV-formatted MNIST data (`mnist_test.csv`)
  - Stores image pixel values and labels into `Matrix` objects
  - Includes ASCII-based image visualization

- **ASCII Visualization**
  - Converts 28×28 grayscale pixel arrays into readable text patterns using ASCII intensity mapping

---

Made with <3 by MHD
