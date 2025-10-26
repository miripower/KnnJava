import weka.core.converters.ConverterUtils.DataSource;
import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.Standardize;
import weka.classifiers.lazy.IBk;
import weka.classifiers.Evaluation;
import java.util.Random;

public class KnnConLibreria {

    // Función para calcular matriz de correlación (Formula de Pearson)
    public static double pearsonCorrelation(double[] x, double[] y) {
        int n = x.length;
        double sumX = 0, sumY = 0, sumXY = 0, sumX2 = 0, sumY2 = 0;
        for (int i = 0; i < n; i++) {
            sumX += x[i];
            sumY += y[i];
            sumXY += x[i] * y[i];
            sumX2 += x[i] * x[i];
            sumY2 += y[i] * y[i];
        }
        double numerator = n * sumXY - sumX * sumY;
        double denominator = Math.sqrt((n * sumX2 - sumX * sumX) * (n * sumY2 - sumY * sumY));
        return (denominator == 0) ? 0 : numerator / denominator;
    }

    public static void main(String[] args) throws Exception {
        // Carga del dataset
        DataSource source = new DataSource("C:\\Program Files\\Weka-3-8-6\\data\\iris.arff");
        Instances data = source.getDataSet();

        if (data.classIndex() == -1)
            data.setClassIndex(data.numAttributes() - 1);

        // Estandarización
        Standardize standardize = new Standardize();
        standardize.setInputFormat(data);
        Instances standardizedData = Filter.useFilter(data, standardize);

        // Matriz de correlación usando la función pearsonCorrelation
        int numAttrs = data.numAttributes() - 1;
        double[][] corrMatrix = new double[numAttrs][numAttrs];
        for (int i = 0; i < numAttrs; i++) {
            double[] xi = data.attributeToDoubleArray(i);
            for (int j = 0; j < numAttrs; j++) {
                double[] yj = data.attributeToDoubleArray(j);
                corrMatrix[i][j] = pearsonCorrelation(xi, yj);
            }
        }

        // Imprimir matriz de correlación alineada
        int maxAttrLen = 0;
        for (int i = 0; i < numAttrs; i++)
            maxAttrLen = Math.max(maxAttrLen, data.attribute(i).name().length());

        System.out.println("Matriz de correlación:");
        System.out.printf("%" + (maxAttrLen + 2) + "s", "");
        for (int j = 0; j < numAttrs; j++)
            System.out.printf("%" + (maxAttrLen + 10) + "s", data.attribute(j).name());
        System.out.println();

        for (int i = 0; i < numAttrs; i++) {
            System.out.printf("%" + (maxAttrLen + 2) + "s", data.attribute(i).name());
            for (int j = 0; j < numAttrs; j++)
                System.out.printf("%" + (maxAttrLen + 10) + ".2f", corrMatrix[i][j]);
            System.out.println();
        }
        System.out.println();

        // División entrenamiento/prueba
        standardizedData.randomize(new Random(1));
        int trainSize = (int) Math.round(standardizedData.numInstances() * 0.8);
        int testSize = standardizedData.numInstances() - trainSize;
        Instances train = new Instances(standardizedData, 0, trainSize);
        Instances test = new Instances(standardizedData, trainSize, testSize);

        // KNN
        IBk knn = new IBk(5);
        knn.buildClassifier(train);

        // Evaluación
        Evaluation eval = new Evaluation(train);
        eval.evaluateModel(knn, test);

        System.out.println("Resultados del modelo KNN");
        System.out.printf("Precisión: %.2f%%\n\n", eval.pctCorrect());

        // Matriz de confusión
        double[][] confusionMatrix = eval.confusionMatrix();
        int numClasses = data.classAttribute().numValues();

        int maxClassLen = 0;
        for (int i = 0; i < numClasses; i++)
            maxClassLen = Math.max(maxClassLen, data.classAttribute().value(i).length());

        System.out.println("Matriz de confusión (valores absolutos y %):");
        System.out.printf("%" + (maxClassLen + 2) + "s", "");
        for (int j = 0; j < numClasses; j++)
            System.out.printf("%" + (maxClassLen + 15) + "s", data.classAttribute().value(j));
        System.out.println();

        for (int i = 0; i < numClasses; i++) {
            System.out.printf("%" + (maxClassLen + 2) + "s", data.classAttribute().value(i));
            double rowSum = 0;
            for (int j = 0; j < numClasses; j++) rowSum += confusionMatrix[i][j];
            for (int j = 0; j < numClasses; j++) {
                double percent = (rowSum == 0) ? 0 : (confusionMatrix[i][j] / rowSum * 100);
                System.out.printf("%10.0f (%6.2f%%)", confusionMatrix[i][j], percent);
            }
            System.out.println();
        }
    }
}
