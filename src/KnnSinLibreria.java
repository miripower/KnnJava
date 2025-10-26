import weka.core.converters.ConverterUtils.DataSource;
import weka.core.Instances;
import java.util.*;

public class KnnSinLibreria {

    // Función para calcular distancia euclidiana
    public static double euclideanDistance(double[] a, double[] b) {
        double sum = 0.0;
        for (int i = 0; i < a.length; i++) {
            sum += Math.pow(a[i] - b[i], 2);
        }
        return Math.sqrt(sum);
    }

    // KNN manual
    public static String predict(double[][] trainData, String[] trainLabels, double[] testInstance, int k) {
        List<double[]> distances = new ArrayList<>();
        for (int i = 0; i < trainData.length; i++) {
            distances.add(new double[]{euclideanDistance(trainData[i], testInstance), i});
        }
        distances.sort(Comparator.comparingDouble(a -> a[0]));
        Map<String, Integer> votes = new HashMap<>();
        for (int i = 0; i < k; i++) {
            int idx = (int) distances.get(i)[1];
            votes.put(trainLabels[idx], votes.getOrDefault(trainLabels[idx], 0) + 1);
        }
        return Collections.max(votes.entrySet(), Map.Entry.comparingByValue()).getKey();
    }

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
        // Cargar dataset
        DataSource source = new DataSource("C:\\Program Files\\Weka-3-8-6\\data\\iris.arff");
        Instances data = source.getDataSet();
        if (data.classIndex() == -1)
            data.setClassIndex(data.numAttributes() - 1);

        int numInstances = data.numInstances();
        int numAttrs = data.numAttributes() - 1;

        // Convertir datos a array double y etiquetas
        double[][] allData = new double[numInstances][numAttrs];
        String[] allLabels = new String[numInstances];
        for (int i = 0; i < numInstances; i++) {
            for (int j = 0; j < numAttrs; j++) {
                allData[i][j] = data.instance(i).value(j);
            }
            allLabels[i] = data.instance(i).stringValue(data.classIndex());
        }

        // Matriz de correlación
        double[][] corrMatrix = new double[numAttrs][numAttrs];
        for (int i = 0; i < numAttrs; i++) {
            double[] xi = new double[numInstances];
            for (int n = 0; n < numInstances; n++) xi[n] = allData[n][i];
            for (int j = 0; j < numAttrs; j++) {
                double[] yj = new double[numInstances];
                for (int n = 0; n < numInstances; n++) yj[n] = allData[n][j];
                corrMatrix[i][j] = pearsonCorrelation(xi, yj);
            }
        }

        // Imprimir matriz de correlación
        int maxAttrLen = 0;
        for (int i = 0; i < numAttrs; i++) maxAttrLen = Math.max(maxAttrLen, data.attribute(i).name().length());
        System.out.println("Matriz de correlación:");
        System.out.printf("%" + (maxAttrLen + 2) + "s", "");
        for (int j = 0; j < numAttrs; j++) System.out.printf("%" + (maxAttrLen + 10) + "s", data.attribute(j).name());
        System.out.println();
        for (int i = 0; i < numAttrs; i++) {
            System.out.printf("%" + (maxAttrLen + 2) + "s", data.attribute(i).name());
            for (int j = 0; j < numAttrs; j++) {
                System.out.printf("%" + (maxAttrLen + 10) + ".2f", corrMatrix[i][j]);
            }
            System.out.println();
        }
        System.out.println();

        // Dividir en entrenamiento/prueba
        Random rand = new Random(1);
        for (int i = numInstances - 1; i > 0; i--) {
            int j = rand.nextInt(i + 1);
            double[] tmp = allData[i]; allData[i] = allData[j]; allData[j] = tmp;
            String tmpLabel = allLabels[i]; allLabels[i] = allLabels[j]; allLabels[j] = tmpLabel;
        }
        int trainSize = (int) (0.8 * numInstances);
        int testSize = numInstances - trainSize;
        double[][] trainData = Arrays.copyOfRange(allData, 0, trainSize);
        String[] trainLabels = Arrays.copyOfRange(allLabels, 0, trainSize);
        double[][] testData = Arrays.copyOfRange(allData, trainSize, numInstances);
        String[] testLabels = Arrays.copyOfRange(allLabels, trainSize, numInstances);

        // KNN manual
        int k = 5;
        String[] predictions = new String[testSize];
        for (int i = 0; i < testSize; i++) predictions[i] = predict(trainData, trainLabels, testData[i], k);

        // Precisión
        int correct = 0;
        for (int i = 0; i < testSize; i++) if (predictions[i].equals(testLabels[i])) correct++;
        System.out.printf("Precisión: %.2f%%\n\n", 100.0 * correct / testSize);

        // Matriz de confusión
        Set<String> classesSet = new TreeSet<>(Arrays.asList(allLabels));
        String[] classes = classesSet.toArray(new String[0]);
        int[][] confusion = new int[classes.length][classes.length];
        Map<String, Integer> classIndex = new HashMap<>();
        for (int i = 0; i < classes.length; i++) classIndex.put(classes[i], i);

        for (int i = 0; i < testSize; i++) {
            int actual = classIndex.get(testLabels[i]);
            int pred = classIndex.get(predictions[i]);
            confusion[actual][pred]++;
        }

        int maxClassLen = 0;
        for (String cls : classes) maxClassLen = Math.max(maxClassLen, cls.length());
        System.out.println("Matriz de confusión:");
        System.out.printf("%" + (maxClassLen + 2) + "s", "");
        for (String cls : classes) System.out.printf("%" + (maxClassLen + 10) + "s", cls);
        System.out.println();
        for (int i = 0; i < classes.length; i++) {
            System.out.printf("%" + (maxClassLen + 2) + "s", classes[i]);
            for (int j = 0; j < classes.length; j++) {
                System.out.printf("%" + (maxClassLen + 10) + "d", confusion[i][j]);
            }
            System.out.println();
        }
    }
}