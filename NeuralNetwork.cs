using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace OcrMLPApp
{
    public class NeuralNetwork
    {
        private int inputSize;
        private int hiddenSize;
        private int outputSize;

        private double[] hidden;
        private double[] output;

        private double[,] weightsInputHidden;
        private double[,] weightsHiddenOutput;

        private double[] biasHidden;
        private double[] biasOutput;

        public double learningRate = 0.1;
        private Random rnd = new Random();

        public NeuralNetwork(int inputSize, int hiddenSize, int outputSize)
        {
            this.inputSize = inputSize;
            this.hiddenSize = hiddenSize;
            this.outputSize = outputSize;

            hidden = new double[hiddenSize];
            output = new double[outputSize];

            weightsInputHidden = new double[inputSize, hiddenSize];
            weightsHiddenOutput = new double[hiddenSize, outputSize];

            biasHidden = new double[hiddenSize];
            biasOutput = new double[outputSize];

            InitializeWeights();
        }

        private void InitializeWeights()
        {
            for (int i = 0; i < inputSize; i++)
                for (int j = 0; j < hiddenSize; j++)
                    weightsInputHidden[i, j] = rnd.NextDouble() * 2 - 1;

            for (int i = 0; i < hiddenSize; i++)
                for (int j = 0; j < outputSize; j++)
                    weightsHiddenOutput[i, j] = rnd.NextDouble() * 2 - 1;

            for (int i = 0; i < hiddenSize; i++)
                biasHidden[i] = rnd.NextDouble() * 2 - 1;

            for (int i = 0; i < outputSize; i++)
                biasOutput[i] = rnd.NextDouble() * 2 - 1;
        }

        private double Sigmoid(double x) => 1.0 / (1.0 + Math.Exp(-x));
        private double SigmoidDerivative(double x) => x * (1 - x);

        public double[] Predict(double[] inputs)
        {
            // İleri yayılım
            for (int i = 0; i < hiddenSize; i++)
            {
                hidden[i] = biasHidden[i];
                for (int j = 0; j < inputSize; j++)
                    hidden[i] += inputs[j] * weightsInputHidden[j, i];

                hidden[i] = Sigmoid(hidden[i]);
            }

            for (int i = 0; i < outputSize; i++)
            {
                output[i] = biasOutput[i];
                for (int j = 0; j < hiddenSize; j++)
                    output[i] += hidden[j] * weightsHiddenOutput[j, i];

                output[i] = Sigmoid(output[i]);
            }

            return output;
        }

        public void Train(double[] inputs, double[] targets)
        {
            

            Predict(inputs); // ileri yayılım

            double[] outputErrors = new double[outputSize];
            double[] hiddenErrors = new double[hiddenSize];

            for (int i = 0; i < outputSize; i++)
            {
                outputErrors[i] = targets[i] - output[i];
            }

            // Çıkış -> Gizli Ağırlık Güncelle
            for (int i = 0; i < outputSize; i++)
            {
                double delta = outputErrors[i] * SigmoidDerivative(output[i]);
                for (int j = 0; j < hiddenSize; j++)
                {
                    weightsHiddenOutput[j, i] += learningRate * delta * hidden[j];
                }
                biasOutput[i] += learningRate * delta;
            }

            // Gizli katman hatası
            for (int i = 0; i < hiddenSize; i++)
            {
                double error = 0;
                for (int j = 0; j < outputSize; j++)
                {
                    error += outputErrors[j] * weightsHiddenOutput[i, j];
                }
                hiddenErrors[i] = error * SigmoidDerivative(hidden[i]);
            }

            // Giriş -> Gizli Ağırlık Güncelle
            for (int i = 0; i < hiddenSize; i++)
            {
                for (int j = 0; j < inputSize; j++)
                {
                    weightsInputHidden[j, i] += learningRate * hiddenErrors[i] * inputs[j];
                }
                biasHidden[i] += learningRate * hiddenErrors[i];
            }
        }
    }

  
}
