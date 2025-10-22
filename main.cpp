#include<iostream>
#include<math.h>
#include <fstream>
#include <sstream>
#include <vector>
#include <iomanip>
#include"matrix.h"
#include"neural_network.h"
using namespace std;


int readImages(Matrix* images, Matrix* labels, const string& filePath){
    ifstream file(filePath);
    if (!file.is_open()) {
        cerr << "Error opening file: " << filePath << endl;
        return 0;
    }

    string line;

    // Skip the first line (header)
    if (getline(file, line)) {
        //cout << "Skipping header: " << line << endl;
    }

    int imageIndex = 0;

    while (getline(file, line)) {
        stringstream ss(line);
        string value;

        // Read the label (first value in the line)
        getline(ss, value, ',');
        double label = stoi(value);
        (*labels)[imageIndex][0] = label;

        // Read the pixel values
        int index = 0;
        while (getline(ss, value, ',')) {
            (*images)[imageIndex][index] = stoi(value); // Directly fill the flattened matrix
            index++;
        }

        imageIndex++;
    }

    file.close();
    return imageIndex;
}


void plotMatrix(const double* flatMatrix) {
    // Define ASCII characters for intensity levels
    const string intensityMap = ".:-=+*#%@";
    int levels = intensityMap.size();

    for (int i = 0; i < 28; ++i) {
        for (int j = 0; j < 28; ++j) {
            // Map the flattened array index to 2D grid
            int pixel = static_cast<int>(flatMatrix[i * 28 + j]);
            int index = (pixel * (levels - 1)) / 255;
            cout << intensityMap[index] << " ";
        }
        cout << endl;
    }
    cout << endl;
}


double carre(double a){
    return a*a;
}

int main(int argc, char* argv[]){
    int inputsize = 10000;
    Matrix* X = new Matrix(inputsize, 28*28);
    Matrix* y = new Matrix(inputsize, 1);
    int lines = readImages(X, y, "mnist_test.csv");

    NN_model *model = new NN_model();
    cout << "Lines = " << lines << endl;
    //try{
        model->fit(X, y);
    //}catch(MatrixException& e){
    //    std::cerr << e.message << '\n';
    //}

    return 0;
}
