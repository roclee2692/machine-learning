# Core Machine Learning Algorithms

[中文](README.md) · **English** · [Deutsch](README_DE.md)

Learn machine learning with Python, from linear regression, classification and clustering to neural networks, time-series forecasting and Transformers. Run a small example, inspect the plots, then read the theory behind each step. The teaching materials are mainly in Chinese; code, exercises, solutions and figures vary by chapter.

## Quick start: linear regression

Start with Chapter 01. Its main script generates data locally, so you do not need to download a dataset or install PyTorch. It compares gradient descent, the normal equation and scikit-learn on the same split, then illustrates multiple regression, regularization and polynomial regression.

```bash
git clone https://github.com/roclee2692/machine-learning.git
cd machine-learning
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. From the repository root, run:

```bash
python -m pip install numpy pandas matplotlib scikit-learn
python "01-线性回归/02-代码实现.py"
```

On a desktop, close each plot window to continue. On a headless machine, set `MPLBACKEND=Agg` to check that the script finishes without displaying figures. If Chinese plot labels are missing, install a suitable font such as Noto Sans CJK SC; proprietary font files are not bundled.

**Suggested path:** [theory](01-线性回归/01-理论讲解.md) → [code](01-线性回归/02-代码实现.py) and [gradient-descent visualization](01-线性回归/梯度下降可视化.py) → [exercises](01-线性回归/03-练习题.md) → [solutions](01-线性回归/04-答案详解.py). The chapter's [California Housing mini-project](01-线性回归/california-housing-linear-regression/README.md) is a separate continuous-value regression task; it downloads the dataset if it is not cached.

## Chapters

| Directory | What to study |
|---|---|
| [00-基础知识](00-基础知识/) | Feature engineering guide |
| [01-线性回归](01-线性回归/) | From-scratch implementation, scikit-learn comparison and gradient-descent visuals |
| [02-逻辑回归](02-逻辑回归/) | Binary and multiclass classification with Iris examples |
| [03-决策树与随机森林](03-决策树与随机森林/) | Information gain, Gini impurity and hyperparameter tuning |
| [04-KNN与SVM](04-KNN与SVM/) | Distance metrics, kernel methods and classification comparisons |
| [05-聚类算法](05-聚类算法/) | K-means, hierarchical clustering and DBSCAN |
| [06-神经网络与深度学习基础](06-神经网络与深度学习基础/) | NumPy MLP from scratch with a PyTorch counterpart |
| [07-CNN与RNN](07-CNN与RNN/) | CNN, RNN and LSTM on Fashion-MNIST |
| [08-复杂非线性回归](08-复杂非线性回归/) | ETTh1 forecasting and ensemble methods for nonlinear regression |
| [09-Transform](09-Transform/) | Transformer fundamentals and AG News text classification |

## Datasets and how to run the examples

- **Iris:** the [CSV](数据集/iris.csv) is available for the from-scratch linear regression exercise; Chapter 02's main script uses scikit-learn's built-in Iris dataset.
- **Fashion-MNIST:** the [training and test data](数据集/FashionMNIST/raw/) are included. Chapter 07 requires PyTorch and torchvision. The script resolves its relative data path from the working directory, so run from the chapter directory; missing data may trigger a download:

```bash
cd "07-CNN与RNN"
python "02-代码实现.py"
```

- **ETTh1:** the Chapter 08 [LSTM script](08-复杂非线性回归/LSTM/main_single.py) defaults to the bundled [ETTh1 CSV](08-复杂非线性回归/LSTM/data/ETTh1.csv). The older local guide still refers to synthetic data; use the current script as the reference. See also the separate [ensemble regression example](08-复杂非线性回归/集成算法复杂非线性回归/README.md).
- **AG News:** Chapter 09's [PyTorch classifier](09-Transform/02-代码实现.py) reads the [AG News CSV files](数据集/ag_news/) for text classification, not machine translation. Chapters 07 and 09 use CUDA if available, otherwise CPU. Other examples have chapter-specific requirements.

## Reading the example results

- **Chapters 03–04:** the California Housing classification examples define their binary labels using the median of the entire dataset. This is a teaching definition, not a threshold independent of the holdout set. Chapter 04 scales the full outer training split before inner cross-validation for tuning; its printed speed and memory rankings are fixed text, not measurements. Chapter 03's full grid search is not a quick smoke test.
- **Chapters 05–06:** Chapter 05 includes DBSCAN noise (`-1`) as a label in its silhouette calculation. Chapter 06's finite-difference illustration checks only the first weight matrix, `W1`; the console banner does not establish that all backpropagation gradients passed a test.
- **Chapters 07–08:** Chapter 07 trains each model for five epochs, evaluates the official test set each epoch and ranks by the final epoch's test accuracy. Recorded time includes evaluation and logging. Chapter 08 joins overlapping prediction windows in a plot; do not read it as a continuous sequence of unique time points. These figures and scores illustrate the methods rather than establish general performance rankings.

## License

There is no separate license file at the repository root. Check the applicable terms before reusing code or redistributing data.
