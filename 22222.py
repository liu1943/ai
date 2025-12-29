from sklearn import svm, datasets
import matplotlib.pyplot as plt
from sklearn.inspection import DecisionBoundaryDisplay

iris = datasets.load_iris()
X = iris.data[:, :2]
y = iris.target

models = {
    "Linear": svm.SVC(kernel="linear"),
    "RBF": svm.SVC(kernel="rbf", gamma=0.5),
    "Poly": svm.SVC(kernel="poly", degree=3)
}

plt.figure(figsize=(12,4))
for i, (name, model) in enumerate(models.items()):
    model.fit(X, y)
    plt.subplot(1,3,i+1)
    DecisionBoundaryDisplay.from_estimator(model, X)
    plt.scatter(X[:,0], X[:,1], c=y)
    plt.title(name)
plt.show()