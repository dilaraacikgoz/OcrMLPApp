using System;
using System.Collections.Generic;
using System.Drawing;
using System.Linq;
using System.Windows.Forms;

namespace OcrMLPApp
{
    public partial class Form1 : Form
    {
        bool modelEgitildiMi = false;

        public Form1()
        {
            InitializeComponent();
        }
        List<TrainingSample> trainingSet = new List<TrainingSample>();
        NeuralNetwork nn;

        
        int[,] inputMatrix = new int[7, 5]; // Siyah: 1, Beyaz: 0
                                            // 5 eğitim verisi (A-B-C-D-E), her biri 7x5
        int[,,] trainingData = new int[5, 7, 5]
        {
            { // A
                {0,0,1,0,0},
                {0,1,0,1,0},
                {1,0,0,0,1},
                {1,0,0,0,1},
                {1,1,1,1,1},
                {1,0,0,0,1},
                {1,0,0,0,1}
            },
            { // B
                {1,1,1,1,0},
                {1,0,0,0,1},
                {1,0,0,0,1},
                {1,1,1,1,0},
                {1,0,0,0,1},
                {1,0,0,0,1},
                {1,1,1,1,0}
            },
            { // C
                {0,0,1,1,1},
                {0,1,0,0,0},
                {1,0,0,0,0},
                {1,0,0,0,0},
                {1,0,0,0,0},
                {0,1,0,0,0},
                {0,0,1,1,1}
            },
            { // D
                {1,1,1,0,0},
                {1,0,0,1,0},
                {1,0,0,0,1},
                {1,0,0,0,1},
                {1,0,0,0,1},
                {1,0,0,1,0},
                {1,1,1,0,0}
            },
            { // E
                {1,1,1,1,1},
                {1,0,0,0,0},
                {1,0,0,0,0},
                {1,1,1,1,1},
                {1,0,0,0,0},
                {1,0,0,0,0},
                {1,1,1,1,1}
            }
        };

        // Çıkış katmanı: 5 adet hedef çıktı vektörü
        int[,] desiredOutputs = new int[5, 5]
        {
            {0, 0, 0, 0, 1}, // A
            {0, 0, 0, 1, 0}, // B
            {0, 0, 1, 0, 0}, // C
            {0, 1, 0, 0, 0}, // D
            {1, 0, 0, 0, 0}  // E
        };

        private void HazirlariYap()
        {
            trainingSet.Clear(); // Eski verileri temizle (varsa)

            for (int sample = 0; sample < 5; sample++) // A, B, C, D, E
            {
                double[] inputs = new double[35];
                int index = 0;

                for (int i = 0; i < 7; i++)
                {
                    for (int j = 0; j < 5; j++)
                    {
                        inputs[index++] = trainingData[sample, i, j];
                    }
                }

                double[] outputs = new double[5];
                for (int k = 0; k < 5; k++)
                {
                    outputs[k] = desiredOutputs[sample, k];
                }

                trainingSet.Add(new TrainingSample(inputs, outputs));
            }
           
        }

        private void MatrixButton_Click(object sender, EventArgs e)
        {
            Button btn = sender as Button;

            if (btn == null || !btn.Name.StartsWith("btn_"))
                return;

            // Buton ismini parçala: örneğin "btn_3_2"
            string[] parts = btn.Name.Split('_');
            int row = int.Parse(parts[1]);
            int col = int.Parse(parts[2]);

            // Değer değiştir ve renk güncelle
            if (inputMatrix[row, col] == 0)
            {
                inputMatrix[row, col] = 1;
                btn.BackColor = Color.Black;
            }
            else
            {
                inputMatrix[row, col] = 0;
                btn.BackColor = Color.White;
            }
        }

        private void btnPredict_Click(object sender, EventArgs e)
        {
            // inputMatrix değerini test için göster
            string debug = "";
            for (int i = 0; i < 7; i++)
            {
                for (int j = 0; j < 5; j++)
                {
                    debug += inputMatrix[i, j] + " ";
                }
                debug += Environment.NewLine;
            }

            MessageBox.Show(debug, "Input Matrisi");
        }

       private void btnTrain_Click(object sender, EventArgs e)
{
    try
    {
        if (!double.TryParse(txtEpsilon.Text, out double epsilon))
        {
            MessageBox.Show("Lütfen geçerli bir epsilon değeri giriniz.");
            return;
        }

        // Eğitim parametrelerini ayarla
        nn.learningRate = epsilon;

        int epoch = 10000; // Eğitim döngü sayısı
        double error = 0;

        for (int i = 0; i < epoch; i++)
        {
            error = 0;
            foreach (var sample in trainingSet)
            {
                nn.Train(sample.Inputs, sample.Outputs);
                var outputs = nn.Predict(sample.Inputs);

                for (int j = 0; j < outputs.Length; j++)
                {
                    error += Math.Pow(sample.Outputs[j] - outputs[j], 2);
                }
            }

            error /= trainingSet.Count;

            if (error < 0.01)
                break;
        }

        modelEgitildiMi = true; // Bu satır çok önemli!
        MessageBox.Show("Eğitim tamamlandı. Ortalama hata: " + error.ToString("F4"));
    }
    catch (Exception ex)
    {
        MessageBox.Show("Eğitim sırasında bir hata oluştu: " + ex.Message);
    }
}

        private void btnTahminEt_Click(object sender, EventArgs e)
        {
            if (!modelEgitildiMi)
            {
                MessageBox.Show("Lütfen önce modeli eğitin (Modeli Eğit butonuna basın).");
                return;
            }

            double[] input = new double[35];
            int index = 0;

            // Matrix değerlerini okuyup, input dizisine doldur
            for (int i = 0; i < 7; i++)
            {
                for (int j = 0; j < 5; j++)
                {
                    input[index++] = inputMatrix[i, j]; // Matrix değerlerini kullan
                }
            }

            var result = nn.Predict(input);
            int tahmin = Array.IndexOf(result, result.Max());

            // Doğru sıralama: Eğitim çıktı vektörleri ile aynı sırada
            string[] harfler = { "E", "D", "C", "B", "A" };

            string sonucMetni = "Tahmin Skorları:\n";
            for (int i = 0; i < harfler.Length; i++)
            {
                sonucMetni += $"{harfler[i]}: {result[i]:F4}\n";
            }
            sonucMetni += $"\nTahmin edilen harf: {harfler[tahmin]}";

            lblStatus.Text = sonucMetni;

        }

        private void btnTemizle_Click(object sender, EventArgs e)
        {
            // Önce tüm matrix değerlerini sıfırla
            for (int i = 0; i < 7; i++)
            {
                for (int j = 0; j < 5; j++)
                {
                    inputMatrix[i, j] = 0; // Matrix'i sıfırla

                    // Ayrıca butonları da beyaz yap
                    Button btn = this.Controls.Find($"btn_{i}_{j}", true).FirstOrDefault() as Button;
                    if (btn != null)
                        btn.BackColor = Color.White;
                }
            }
        }
        public class TrainingSample
        {
            public double[] Inputs { get; set; }    // 35 uzunlukta vektör
            public double[] Outputs { get; set; }   // 5 uzunlukta hedef vektör

            public TrainingSample(double[] inputs, double[] outputs)
            {
                Inputs = inputs;
                Outputs = outputs;
            }
        }

        private void Form1_Load(object sender, EventArgs e)
        {
            HazirlariYap();
            nn = new NeuralNetwork(35, 15, 5);
        }
    }
}