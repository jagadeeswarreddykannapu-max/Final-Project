import numpy as np
from sklearn.linear_model import LogisticRegression
np.random.seed(42)
N = 500
x1 = np.random.normal(size=N)
logit = -0.3 + 1.5 * x1
p = 1 / (1 + np.exp(-logit))
y = np.random.binomial(1, p)
X = x1.reshape(-1,1)
model = LogisticRegression(solver='lbfgs')
model.fit(X, y)
print('Coef:', model.coef_, 'Intercept:', model.intercept_)

import matplotlib.pyplot as plt
probs = model.predict_proba(X)[:,1]
plt.scatter(p, probs, alpha=0.4)
plt.xlabel('True Probability')
plt.ylabel('Predicted Probability')
plt.title('Calibration Plot')
plt.show()

import numpy as np
np.random.seed(1)
N=500
x1 = np.random.normal(size=N)
log_mu = 0.3 + 0.8*x1
mu = np.exp(log_mu)
y = np.random.poisson(mu)

import statsmodels.api as sm
X = sm.add_constant(x1)
poisson = sm.GLM(y, X, family=sm.families.Poisson())
result = poisson.fit()
print(result.summary())
