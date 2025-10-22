#ifndef __NN__
    #define __NN__
    #include "matrix.h"

    class NN_model{
        public:
            Matrix *weight1;
            Matrix *bias1;
            Matrix *weight2;
            Matrix *bias2;
            Matrix *weight3;
            Matrix *bias3;
        public:
            NN_model();
            ~NN_model();
            void fit(Matrix*, Matrix*);
            void predict(Matrix*) const;
            double computeLoss(const Matrix& output, const Matrix& labels);
            double accuracy(Matrix&, Matrix&) const;
    };

#endif
