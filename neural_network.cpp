#include<math.h>
#include <iostream>
#include "neural_network.h"
#define INPUT_SIZE 60000


double Relu(double x){
    return x>0 ? x : 0;
}

double d_Relu(double x){
    return x>0 ? 1 : 0;
}

Matrix Softmax(Matrix output){
    Matrix ret(output.getL(), output.getC());
    for(int i=0; i<INPUT_SIZE; i++){
        double s = 0;
        for(int j=0; j<output.getC(); j++)
            s += exp(output[i][j]);
        for(int j=0; i<output.getC(); j++)
            ret[i][j] = exp(output[i][j]) / s;
    }
    return ret;
}

Matrix d_Softmax(const Matrix& output) {
    int num_samples = output.getL(); // Number of samples
    int num_classes = output.getC(); // Number of classes

    Matrix gradient(num_samples, num_classes);

    for (int i = 0; i < num_samples; i++) {
        // For each sample, compute the gradient matrix
        for (int j = 0; j < num_classes; j++) {
            double softmax_j = output[i][j]; // softmax(z_j) for the current sample
            double sum = 0.0;

            for (int k = 0; k < num_classes; k++) {
                if (j == k) {
                    // Diagonal elements: softmax_j * (1 - softmax_j)
                    sum += softmax_j * (1 - softmax_j);
                } else {
                    // Off-diagonal elements: -softmax_j * softmax_k
                    sum += -softmax_j * output[i][k];
                }
            }

            gradient[i][j] = sum; // Store the result
        }
    }

    return gradient;
}

NN_model::NN_model() {
    weight1 = new Matrix(28 * 28, 128);
    weight1->initializeHe();
    bias1 = new Matrix(1, 128, 0);
    weight2 = new Matrix(128, 64);
    weight2->initializeHe();
    bias2 = new Matrix(1, 64, 0);
    weight3 = new Matrix(64, 10);
    weight3->initializeXavier();
    bias3 = new Matrix(1, 10, 0);
}

NN_model::~NN_model(){
    delete weight1;
    delete bias1;
    delete weight2;
    delete bias2;
    delete weight3;
    delete bias3;
}


void NN_model::fit(Matrix* X, Matrix* y){
    int num_samples = X->getL();

    // Layer 1: Input -> hidden1
    Matrix hidden1 = (*X) * (*weight1);
    hidden1.apply(Relu);  // Apply ReLU activation to hidden layer
    for (int i = 0; i < hidden1.getL(); ++i)
        for (int j = 0; j < weight1->getC(); ++j)
            hidden1[i][j] += (*bias1)[0][j];  // Add bias to hidden layer

    // Layer 2: hidden1 -> hidden2
    Matrix hidden2 = hidden1 * (*weight2);
    hidden2.apply(Relu);  // Apply ReLU activation to hidden layer
    for (int i = 0; i < hidden2.getL(); ++i)
        for (int j = 0; j < weight2->getC(); ++j)
            hidden2[i][j] += (*bias2)[0][j];  // Add bias to hidden layer

    // Layer 3: hidden2 -> output
    Matrix output = hidden2 * (*weight3);
    for (int i = 0; i < output.getL(); ++i)
        for (int j = 0; j < weight3->getC(); ++j)
            output[i][j] += (*bias3)[0][j];  // Add bias to output layer

    // Apply softmax to output (to get probability distribution)
    output = Softmax(output);

    // Compute loss
    double acc = accuracy(output, *y);
    double loss = computeLoss(output, *y);

    std::cout << "Accuracy = " << acc << std::endl;
    std::cout << "Loss = " << loss << std::endl;

    // Backpropagation
    Matrix d_output = output;
    for (int i = 0; i < num_samples; ++i) {
        int true_class = (int)(*y)[i][0];  // Get the true class index
        d_output[i][true_class] -= 1;  // Subtract 1 from the true class probability
    }
    d_output = (1.0 / num_samples) * d_output;  // Normalize by batch size

    // Backpropagate gradients to hidden layers
    Matrix d_hidden2 = d_output * weight3->Transpose();
    d_hidden2 = d_hidden2.apply(d_Relu);  // Apply derivative of ReLU

    Matrix d_hidden1 = d_hidden2 * weight2->Transpose();
    d_hidden1 = d_hidden1.apply(d_Relu);

    // Compute gradients for weights and biases
    Matrix grad_w3 = hidden2.Transpose() * d_output;  // Gradient for weight3
    Matrix grad_b3 = d_output.sumRows();  // Gradient for bias3

    Matrix grad_w2 = hidden1.Transpose() * d_hidden2;  // Gradient for weight2
    Matrix grad_b2 = d_hidden2.sumRows();  // Gradient for bias2

    Matrix grad_w1 = X->Transpose() * d_hidden1;  // Gradient for weight1
    Matrix grad_b1 = d_hidden1.sumRows();  // Gradient for bias1

    // Update weights and biases using gradient descent
    double learning_rate = 0.01;

    *weight3 = *weight3 - (learning_rate * grad_w3);
    *bias3 = *bias3 - (learning_rate * grad_b3);

    *weight2 = *weight2 - (learning_rate * grad_w2);
    *bias2 = *bias2 - (learning_rate * grad_b2);

    *weight1 = *weight1 - (learning_rate * grad_w1);
    *bias1 = *bias1 - (learning_rate * grad_b1);
}


double NN_model::computeLoss(const Matrix& output, const Matrix& labels) {
    double loss = 0.0;
    int num_samples = output.getL(); // Number of samples
    int num_classes = output.getC(); // Number of classes

    for (int i = 0; i < num_samples; i++) {
        // Get the true class index from the labels matrix
        int true_class = static_cast<int>(labels[i][0]);

        // Ensure the class index is valid
        if (true_class < 0 || true_class >= num_classes) {
            throw MatrixException("Invalid class index in labels!");
        }

        // Access the softmax probability for the true class
        double predicted_prob = output[i][true_class];

        // Avoid log(0) by adding a small epsilon
        loss += -log(predicted_prob + 1e-8);
    }

    // Return the average loss
    return loss / num_samples;
}

double NN_model::accuracy(Matrix& output, Matrix& y) const{
    int oks = 0;
    for(int i=0; i<output.getL(); i++){
        double max = -1;
        int predicted_class = -1;

        for(int j = 0; j < output.getC(); j++) {
            if(output[i][j] > max) {
                max = output[i][j];
                predicted_class = j;
            }
        }

        if((int)max == y[i][0])
            oks++;
    }
    return (double)oks/output.getL();
}

