# Grundlegende Algorithmen des maschinellen Lernens

[中文](README.md) · [English](README_EN.md) · **Deutsch**

Maschinelles Lernen praktisch mit Python: von linearer Regression, Klassifikation und Clustering bis zu neuronalen Netzen, Zeitreihenprognosen und Transformern. Führe zuerst ein kleines Beispiel aus, sieh dir die Diagramme an und lies anschließend die Theorie zu den einzelnen Schritten. Die Lernmaterialien sind überwiegend auf Chinesisch. Code, Übungen, Lösungen und Abbildungen unterscheiden sich je nach Kapitel.

## Schnellstart: lineare Regression

Beginne mit Kapitel 01. Das Hauptskript erzeugt seine Beispieldaten lokal; dafür brauchst du weder einen Datensatz herunterzuladen noch PyTorch zu installieren. Es vergleicht Gradientenabstieg, Normalengleichung und scikit-learn bei derselben Datenaufteilung und zeigt anschließend multiple Regression, Regularisierung und polynomiale Regression.

```bash
git clone https://github.com/roclee2692/machine-learning.git
cd machine-learning
python -m venv .venv
```

Aktiviere die Umgebung mit `source .venv/bin/activate` unter macOS/Linux oder `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Führe dann im Hauptverzeichnis aus:

```bash
python -m pip install numpy pandas matplotlib scikit-learn
python "01-线性回归/02-代码实现.py"
```

Mit grafischer Oberfläche schließt du jeweils das Diagrammfenster, um fortzufahren. Ohne grafische Oberfläche kannst du `MPLBACKEND=Agg` setzen, um zu prüfen, ob das Skript ohne sichtbare Diagramme durchläuft. Falls chinesische Zeichen in Diagrammen fehlen, installiere eine geeignete Schrift wie Noto Sans CJK SC. Proprietäre Schriftdateien sind nicht enthalten.

**Lernpfad:** [Theorie](01-线性回归/01-理论讲解.md) → [Code](01-线性回归/02-代码实现.py) und [Visualisierung des Gradientenabstiegs](01-线性回归/梯度下降可视化.py) → [Übungen](01-线性回归/03-练习题.md) → [Lösungen](01-线性回归/04-答案详解.py). Das [California-Housing-Miniprojekt](01-线性回归/california-housing-linear-regression/README.md) ist eine separate Regression mit stetiger Zielgröße und lädt die Daten herunter, falls sie noch nicht im Cache liegen.

## Kapitel

| Verzeichnis | Lerninhalte |
|---|---|
| [00-基础知识](00-基础知识/) | Leitfaden zum Feature Engineering |
| [01-线性回归](01-线性回归/) | Eigene Implementierung, Vergleich mit scikit-learn und Visualisierung des Gradientenabstiegs |
| [02-逻辑回归](02-逻辑回归/) | Binäre und Mehrklassenklassifikation mit Iris-Beispielen |
| [03-决策树与随机森林](03-决策树与随机森林/) | Informationsgewinn, Gini-Unreinheit und Hyperparameteroptimierung |
| [04-KNN与SVM](04-KNN与SVM/) | Distanzmaße, Kernelmethoden und Klassifikationsvergleiche |
| [05-聚类算法](05-聚类算法/) | K-Means, hierarchisches Clustering und DBSCAN |
| [06-神经网络与深度学习基础](06-神经网络与深度学习基础/) | Selbst implementiertes NumPy-MLP und PyTorch-Variante |
| [07-CNN与RNN](07-CNN与RNN/) | CNN, RNN und LSTM auf Fashion-MNIST |
| [08-复杂非线性回归](08-复杂非线性回归/) | ETTh1-Zeitreihenprognose und Ensembleverfahren für nichtlineare Regression |
| [09-Transform](09-Transform/) | Transformer-Grundlagen und Textklassifikation mit AG News |

## Datensätze und Ausführung

- **Iris:** Die [CSV-Datei](数据集/iris.csv) steht für die selbst implementierte lineare Regression zur Verfügung. Das Hauptskript in Kapitel 02 nutzt den Iris-Datensatz von scikit-learn.
- **Fashion-MNIST:** Die [Trainings- und Testdaten](数据集/FashionMNIST/raw/) sind enthalten. Kapitel 07 benötigt PyTorch und torchvision. Da das Skript den relativen Datenpfad vom Arbeitsverzeichnis aus auflöst, starte es im Kapitelverzeichnis. Fehlende Daten können einen Download auslösen:

```bash
cd "07-CNN与RNN"
python "02-代码实现.py"
```

- **ETTh1:** Das [LSTM-Skript aus Kapitel 08](08-复杂非线性回归/LSTM/main_single.py) liest standardmäßig die mitgelieferte [ETTh1-CSV-Datei](08-复杂非线性回归/LSTM/data/ETTh1.csv). Die ältere Anleitung im Ordner erwähnt noch synthetische Daten; maßgeblich ist das aktuelle Skript. Daneben gibt es ein [Beispiel für Ensemble-Regression](08-复杂非线性回归/集成算法复杂非线性回归/README.md).
- **AG News:** Der [PyTorch-Klassifikator aus Kapitel 09](09-Transform/02-代码实现.py) nutzt die [AG-News-CSV-Dateien](数据集/ag_news/) zur Textklassifikation, nicht zur maschinellen Übersetzung. Kapitel 07 und 09 verwenden CUDA, wenn verfügbar, sonst die CPU. Für andere Beispiele gelten die Abhängigkeiten des jeweiligen Kapitels.

## Ergebnisse der Beispiele einordnen

- **Kapitel 03–04:** Die California-Housing-Beispiele bilden die beiden Klassen anhand des Medians des gesamten Datensatzes. Das ist eine didaktische Definition und kein vom zurückgehaltenen Testsatz unabhängiger Schwellenwert. Kapitel 04 skaliert den gesamten äußeren Trainingssatz vor der inneren Kreuzvalidierung zur Optimierung. Die ausgegebenen Vergleiche zu Zeit und Speicher sind fest vorgegeben, keine Messwerte. Die vollständige Gittersuche in Kapitel 03 eignet sich nicht für einen kurzen Probelauf.
- **Kapitel 05–06:** Bei der Silhouettenberechnung in Kapitel 05 zählt das DBSCAN-Rauschlabel `-1` als eigenes Label. Das Finite-Differenzen-Beispiel in Kapitel 06 prüft nur die erste Gewichtsmatrix `W1`. Die Statusmeldung belegt keinen Test aller Backpropagation-Gradienten.
- **Kapitel 07–08:** Kapitel 07 trainiert jedes Modell fünf Epochen lang, wertet den offiziellen Testsatz nach jeder Epoche aus und sortiert nach der Testgenauigkeit der letzten Epoche. Die gemessene Dauer umfasst auch Auswertung und Protokollierung. Kapitel 08 fügt überlappende Prognosefenster in einem Diagramm zusammen; die Darstellung ist keine durchgehende Folge eindeutiger Zeitpunkte. Die Beispiele dienen der Veranschaulichung, nicht einer allgemeinen Rangliste.

## Lizenz

Im Hauptverzeichnis gibt es keine separate Lizenzdatei. Prüfe die jeweiligen Bedingungen, bevor du Code weiterverwendest oder Daten weitergibst.
