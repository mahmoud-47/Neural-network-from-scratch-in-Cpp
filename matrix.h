#ifndef __MATRIXX__
    #define __MATRIXX__
    #include<string>
    #include<iostream>
    #include<ostream>

    using namespace std;

    class MatrixException{
        public:
            string message;

            MatrixException(string);
    };

    class Matrix{
        private:
            double **m;
            int l;
            int c;
        public:
            Matrix() = default;
            Matrix(int l, int c);
            Matrix(int l, int c, int init);
            Matrix(const Matrix&);
            ~Matrix();
            int getL() const;
            int getC() const;
            /* Transpose */
            Matrix Transpose() const;
            Matrix operator*(const Matrix&) const;
            Matrix operator+(const Matrix&) const;
            Matrix operator-(const Matrix&) const;
            Matrix& operator=(const Matrix&);
            double*& operator[](int) const;
            static Matrix Identity(int);
            /** Matrix with random values
             * Parameters :
             * - l : number of lines
             * - c : number of columns
             * - left : left limit of the range
             * - right : right limit of the born (included)
             *
             * Returs : A matrix with random values from [left] to [right]
             */
            static Matrix RandomMatrix(int l, int c, int left, int right);
            friend Matrix operator*(double, const Matrix&);
            friend ostream& operator<<(ostream&, const Matrix&);
            Matrix apply(double(*f)(double));
            Matrix flatten() const;
            /** Matrix with random values
             * Parameters :
             * - left : left limit of the range
             * - right : right limit of the born (included)
             *
             * Returs : A matrix with random values from [left] to [right]
             */
            void randomize(int left, int right);
            //Initialize weights using He
            void initializeHe();
            //Initialize weights using Xavier
            void initializeXavier();
            void plotMatrix();
            Matrix sumRows();
    };

#endif
