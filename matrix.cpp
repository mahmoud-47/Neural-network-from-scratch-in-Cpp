#include <random>
#include <chrono>
#include "matrix.h"
using namespace std;

double random_double(double a, double b, std::mt19937& gen) {
    std::uniform_real_distribution<> dis(a, b); // Distribution for range [a, b]
    return dis(gen);
}

MatrixException::MatrixException(string message){
    this->message = message;
}

Matrix::Matrix(int l, int c){
    if(l<1 || c<1) throw MatrixException("Rows and columns must be at least 1");
    this->l = l;
    this->c = c;
    this->m = new double*[l];
    for(int i=0; i<l; i++)
        m[i] = new double[c];
}

Matrix::Matrix(int l, int c, int init){
    if(l<1 || c<1) throw MatrixException("Rows and columns must be at least 1");
    this->l = l;
    this->c = c;
    this->m = new double*[l];
    for(int i=0; i<l; i++)
        m[i] = new double[c];
    for(int i=0; i<l; i++)
        for(int j=0; j<c; j++)
            m[i][j] = init;
}

Matrix::Matrix(const Matrix& other){
    this->l = other.l;
    this->c = other.c;

    this->m = new double*[l];
    for(int i=0; i<l; i++)
        this->m[i] = new double[c];

    for(int i=0; i<l; i++)
        for(int j=0; j<c; j++)
            this->m[i][j] = other.m[i][j];
}

Matrix::~Matrix(){
    if(!this->m)
        return;
    for(int i=0; i<l; i++)
        delete m[i];
    delete m;
    m = nullptr;
}

int Matrix::getL() const{
    return this->l;
}

int Matrix::getC() const{
    return this->c;
}

Matrix Matrix::Transpose() const{
    Matrix ret(this->c, this->l, 0);
    for(int i=0; i<l; i++)
        for(int j=0; j<c; j++)
            ret.m[j][i] = this->m[i][j];
    return ret;

}

Matrix& Matrix::operator=(const Matrix& other){
    if(&other == this)
        return *this;
    if(this->m){
        for(int i=0; i<l; i++)
            delete m[i];
        delete m;
    }
    this->l = other.l;
    this->c = other.c;
    this->m = new double*[other.l];
    for(int i=0; i<l; i++)
        m[i] = new double[c];

    for(int i=0; i<l; i++)
        for(int j=0; j<c; j++)
            m[i][j] = other.m[i][j];

    return *this;
}

Matrix Matrix::operator*(const Matrix& other) const{
    if(this->c != other.l)
        throw MatrixException("Multiplication Error column matrix1 != lines matrix2");

    Matrix result(this->l, other.c, 0);

    for(int i=0; i<this->l; i++)
        for(int j=0; j<other.c; j++){
            double s = 0;
            for(int k=0; k<this->c; k++)
                s += this->m[i][k] * other.m[k][j];
            result.m[i][j] = s;
        }
    return result;
}

Matrix Matrix::operator+(const Matrix& other) const{
    if(this->l != other.l || this->c != other.c)
        throw MatrixException("Multiplication Error column matrix1 != lines matrix2");

    Matrix result(this->l, this->c, 0);

    for(int i=0; i<this->l; i++)
        for(int j=0; j<this->c; j++)
            result.m[i][j] = this->m[i][j] + other.m[i][j];

    return result;
}

Matrix Matrix::operator-(const Matrix& other) const{
    if(this->l != other.l || this->c != other.c)
        throw MatrixException("Multiplication Error column matrix1 != lines matrix2");

    Matrix result(this->l, this->c, 0);

    for(int i=0; i<this->l; i++)
        for(int j=0; j<this->c; j++)
            result.m[i][j] = this->m[i][j] - other.m[i][j];

    return result;
}

double*& Matrix::operator[](int i) const{
    if(i<0 || i>=this->l)
        throw MatrixException("Incorrect index");
    return this->m[i];
}

Matrix Matrix::Identity(int n){
    Matrix m(n, n, 0);
    for(int i=0; i<n; i++)
        m[i][i] = 1;
    return m;
}

Matrix Matrix::RandomMatrix(int l, int c, int left, int right){
    Matrix m(l, c, 0);

    unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
    std::mt19937 gen(seed);

    for(int i=0; i<l; i++)
        for(int j=0; j<c; j++){
            double randomValue = random_double(left, right, gen);
            m.m[i][j] = randomValue;
        }
    return m;
}

Matrix operator*(double a, const Matrix& m){
    Matrix ret(m);
    for(int i=0; i<m.l; i++)
        for(int j=0; j<m.c; j++)
            ret[i][j] *= a;
    return ret;
}

ostream& operator<<(ostream& os, const Matrix& m){
    os << "[";
    for(int i=0; i<m.l; i++){
        for(int j=0; j<m.c; j++){
            os << m.m[i][j] ;
            if (j != m.c-1)
                os << " , ";
        }
        if(i==m.l-1) os << "]";
        os << endl;
    }
    os << "(" << m.l << "," << m.c << ")" << endl;
    return os;
}

Matrix Matrix::apply(double(*f)(double)){
    Matrix ret(*this);
    for(int i=0; i<this->l; i++)
        for(int j=0; j<this->c; j++)
            ret.m[i][j] = (*f)(this->m[i][j]);
    return ret;
}

Matrix Matrix::flatten() const{
    Matrix ret(1, this->l * this->c, 0);
    int k = 0;
    for(int i=0; i<this->l; i++)
        for(int j=0; j<this->c; j++)
            ret.m[0][k++] = this->m[i][j];
    return ret;

}

void Matrix::randomize(int left, int right){
    unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
    std::mt19937 gen(seed);

    for(int i=0; i<this->l; i++)
        for(int j=0; j<this->c; j++){
            double randomValue = random_double(left, right, gen);
            this->m[i][j] = randomValue;
        }
}

void Matrix::initializeHe() {
    std::random_device rd;
    std::mt19937 gen(rd());
    double stddev = sqrt(2.0 / this->l); // Écart-type
    std::normal_distribution<double> dist(0.0, stddev);

    for (int i = 0; i < this->l; ++i) {
        for (int j = 0; j < this->c; ++j) {
            this->m[i][j] = dist(gen);
        }
    }
}

void Matrix::initializeXavier() {
    std::random_device rd;
    std::mt19937 gen(rd());
    double limit = sqrt(6.0 / (this->l + this->c)); // Calcul de la borne
    std::uniform_real_distribution<double> dist(-limit, limit);

    for (int i = 0; i < this->l; ++i) {
        for (int j = 0; j < this->c; ++j) {
            this->m[i][j] = dist(gen);
        }
    }
}


void Matrix::plotMatrix() {
    // Define ASCII characters for intensity levels
    const string intensityMap = " .:-=+*#%@";
    int levels = intensityMap.size();

    for (int i = 0; i < this->l; ++i) {
        for (int j = 0; j < this->c; ++j) {
            // Map the flattened matrix into a 2D grid
            int pixel = this->m[0][i * 28 + j];
            int index = (pixel * (levels - 1)) / 255; // Map 0-255 to 0-(levels-1)
            cout << intensityMap[index];
        }
        cout << endl; // Newline after each row
    }
    cout << endl;
}

Matrix Matrix::sumRows() {
    Matrix sum(1, this->getC()); // Initialize a row vector to hold sums
    for (int j = 0; j < this->getC(); j++) {
        double rowSum = 0;
        for (int i = 0; i < this->getL(); i++) {
            rowSum += (*this)[i][j];
        }
        sum[0][j] = rowSum;
    }
    return sum;
}
