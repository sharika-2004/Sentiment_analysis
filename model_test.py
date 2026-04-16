from datasets import load_dataset
from transformers import pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

dataset = load_dataset("amazon_polarity")

test_data = dataset['test'].shuffle(seed=42).select(range(100))

texts = [x['content'] for x in test_data]
true_labels = [x['label'] for x in test_data]

classifier = pipeline("sentiment-analysis")

pred_labels = []

for t in texts:
    result = classifier(t[:512])[0]['label']
    if result == 'POSITIVE':
        pred_labels.append(1)
    else:
        pred_labels.append(0)

acc = accuracy_score(true_labels, pred_labels)
print("Accuracy:", acc)

cm = confusion_matrix(true_labels, pred_labels)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.show()