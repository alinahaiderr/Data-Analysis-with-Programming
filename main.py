import pandas as pd
#i)
wine = pd.read_csv('winequalityN.csv')
wine['acceptable'] = wine['quality'] > 5
wine = wine.drop('quality', axis=1)
wine = wine.dropna()

#ii
import seaborn as sns
sns.pairplot(wine.sample(frac=0.4))

#iii
import numpy as np
# Display the correlation matrix
corr_matrix = wine.corr()
print('correlation matrix')
print(corr_matrix)
# Find columns where difference between correlations for bad and good wines is greater than 0.15
bad_wines = wine[wine['acceptable'] == False]
good_wines = wine[wine['acceptable'] == True]
bad_corr = bad_wines.corr()
good_corr = good_wines.corr()
diff_corr = np.abs(bad_corr - good_corr)
print('\n columns where the difference between the correlations for the bad wines and good wines is greater than 0.15 \n')
columns = set()
for col in diff_corr.columns:
if diff_corr[col].max() > 0.15:
columns.add(col)
print(f"{col}: bad corr: {bad_corr[col].max()}, good corr: {good_corr[col].max()}\n")

#b)i)
import statsmodels.api as sm
# Run logistic regression model
X = wine.drop('acceptable', axis=1)
y = wine['acceptable']
X = sm.add_constant(X)
X = pd.get_dummies(X, columns=['type'])
model = sm.Logit(y,X)
results = model.fit()
# Create arrays containing significant and non-significant covariates
significant = []
not_significant = []
pvalues = results.pvalues
for covariate in pvalues.index:
pvalue = pvalues[covariate]
if pvalue < 0.05:
significant.append((covariate, pvalue))
else:
not_significant.append((covariate, pvalue))
# Print arrays
print("Significant covariates:")
for covariate, pvalue in significant:
print(f"{covariate}: {pvalue}")
print("\nNot significant covariates:")
for covariate, pvalue in not_significant:
print(f"{covariate}: {pvalue}")

#b)ii)
# Run logistic regression model
X = wine.drop('acceptable', axis=1)
y = wine['acceptable']
X = sm.add_constant(X)
X = pd.get_dummies(X, columns=['type'])
model = sm.Logit(y,X)
results = model.fit()
# Create arrays containing significant and non-significant covariates
significant = []
not_significant = []
pvalues = results.pvalues
for covariate in pvalues.index:
pvalue = pvalues[covariate]
if pvalue < 0.05:
significant.append((covariate, pvalue))
else:
not_significant.append((covariate, pvalue))
# Fit new logistic regression model with non-significant covariates removed
significant_covariates = [covariate for covariate, pvalue in significant]
X2 = X[significant_covariates]
model2 = sm.Logit(y, X2)
results2 = model2.fit()

from statsmodels.genmod.families import family
from statsmodels.genmod.families.links import logit, probit, cauchy, cloglog
#making x1
X = wine.drop('acceptable', axis=1)
y = wine['acceptable']
X = sm.add_constant(X)
X = pd.get_dummies(X, columns=['type'])
# making x2
# Create arrays containing significant and non-significant covariates
significant = []
not_significant = []
pvalues = results.pvalues
for covariate in pvalues.index:
pvalue = pvalues[covariate]
if pvalue < 0.05:
significant.append((covariate, pvalue))
else:
not_significant.append((covariate, pvalue))
# Fit new logistic regression model with non-significant covariates removed
significant_covariates = [covariate for covariate, pvalue in significant]
X2 = X[significant_covariates]
# Define the link functions to use
link_functions = [logit(), probit(), cauchy(), cloglog()]
link_names = ['Logistic', 'Probit', 'Cauchit', 'Cloglog']
# Fit the two models using different link functions and report their AICs in a table
print('
model1,model2')
for i, link in enumerate(link_functions):
# Fit model 1
glm_model1 = sm.GLM(y, X, family=family.Binomial(link=link))
result1 = glm_model1.fit()
# Fit model 2
glm_model2 = sm.GLM(y, X2, family=family.Binomial(link=link))
result2 = glm_model2.fit()
# Report the AICs of the models
#print(f'{link_names[i]} {result1.aic:.2f} {result2.aic:.2f}')

import numpy as np
import pandas as pd
from statsmodels.genmod.families import family
from statsmodels.genmod.families.links import logit, probit, cauchy, cloglog
#making x1
X = wine.drop('acceptable', axis=1)
y = wine['acceptable']
X = sm.add_constant(X)
X = pd.get_dummies(X, columns=['type'])
# making x2
# Create arrays containing significant and non-significant covariates
significant = []
not_significant = []
pvalues = results.pvalues
for covariate in pvalues.index:
pvalue = pvalues[covariate]
if pvalue < 0.05:
significant.append((covariate, pvalue))
else:
not_significant.append((covariate, pvalue))
# Fit new logistic regression model with non-significant covariates removed
significant_covariates = [covariate for covariate, pvalue in significant]
X2 = X[significant_covariates]
# Fit three models using different transformations of the alcohol covariate and report their AICs
X3 = X2.copy()
X3['log_alcohol'] = np.log(X3['alcohol'] + 1)
glm_model3 = sm.GLM(y, X3, family=family.Binomial())
result3 = glm_model3.fit()
X4 = X2.copy()
X4['alcohol_squared'] = X4['alcohol'] ** 2
glm_model4 = sm.GLM(y, X4, family=family.Binomial())
result4 = glm_model4.fit()
X5 = X2.copy()
X5['log_alcohol'] = np.log(X5['alcohol'] + 1)
X5['alcohol_squared'] = X5['alcohol'] ** 2
glm_model5 = sm.GLM(y, X5, family=family.Binomial())
result5 = glm_model5.fit()
print(f'Model 3 (log(alcohol + 1)): {result3.aic:.2f}')
print(f'Model 4 (alcohol^2): {result4.aic:.2f}')
print(f'Model 5 (log(alcohol + 1) + alcohol^2): {result5.aic:.2f}')

import statsmodels.formula.api as smf
import numpy as np
import pandas as pd
from statsmodels.genmod.families import family
from statsmodels.genmod.families.links import logit, probit, cauchy, cloglog
# Define the formulas for the additional models
formulas = [
'acceptable ~ alcohol + pH + sulphates',
'acceptable ~ alcohol + density + pH',
'acceptable ~ alcohol + chlorides + pH',
'acceptable ~ alcohol + chlorides + density',
'acceptable ~ alcohol + density + sulphates'
]
# Fit the additional models and report their results in a table
print('Formula
AIC')
for formula in formulas:
model = smf.glm(formula=formula, data=wine, family=family.Binomial())
result = model.fit()
print(f'{formula:40} {result.aic:.2f}')

from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import numpy as np
import pandas as pd
from statsmodels.genmod.families import family
from statsmodels.genmod.families.links import logit, probit, cauchy, cloglog
# Fit the specified model
formula = 'acceptable ~ alcohol + density + pH'
model = smf.glm(formula=formula, data=wine, family=family.Binomial())
result = model.fit()
# Compute the predicted probabilities
y_pred = result.predict()
# Compute the false positive rate, true positive rate, and threshold for the ROC curve
fpr, tpr, threshold = roc_curve(y, y_pred)
# Compute the area under the ROC curve
roc_auc = auc(fpr, tpr)
# Plot the ROC curve
plt.plot(fpr, tpr, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver operating characteristic')
plt.legend(loc="lower right")
plt.show()

import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
import numpy as np
import pandas as pd
from statsmodels.genmod.families import family
from statsmodels.genmod.families.links import logit, probit, cauchy, cloglog
# Define the formulas for the models
formulas = [
'acceptable ~ alcohol + pH + sulphates',
'acceptable ~ alcohol + density + pH',
'acceptable ~ alcohol + chlorides + pH',
'acceptable ~ alcohol + chlorides + density',
'acceptable ~ alcohol + density + sulphates'
]
# Fit the models and calculate their AUCs
for formula in formulas:
model = smf.glm(formula=formula, data=wine, family=family.Binomial())
result = model.fit()
y_pred = result.predict()
auc = roc_auc_score(y, y_pred)
print(f'{formula}: AUC = {auc:.2f}')
import pandas as pd
import statsmodels.api as sm
# (i) Import the exams file into the variable exams
exams = pd.read_csv('exams.csv')
# Display the correlation matrix between math skill, literary skill, and writing skill
print(exams[['math score', 'reading score', 'writing score']].corr())

# (ii) Are the correlations individually significantly different from 0?
X = exams[['reading score', 'writing score']]
X = sm.add_constant(X)
y = exams['math score']
model = sm.OLS(y, X).fit()
print('p-values for reading score and writing score:\n', model.pvalues)

#iii Find the optimal linear combination of writing score and reading score to predict math score
print('Optimal coefficients for reading score and writing score:\n', model.params)
optimal_combination = model.params[0] + exams['reading score'] * model.params[1] + exams['writing score'] * model.params[2]
print('Correlation between math score and optimal linear combination:', exams['math score'].corr(optimal_combination))

import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols
exams = pd.read_csv('exams.csv')
# Replace spaces and forward slashes with underscores in column names
exams.columns = exams.columns.str.replace('[ /]', '_', regex=True)
# i
print('\n part 1 \n')
for col in exams.select_dtypes(include='object').columns:
print(f'{col}: {exams[col].unique()}')
print('\n')

# ii
formula = 'math_score ~ ' + ' + '.join(exams.columns.difference(['math_score', 'reading_score', 'writing_score']))
model = ols(formula, data=exams).fit()
print('\npart 2\n')
print(model.summary())

#iii
education_map = {
'some high school': 1,
'high school': 2,
'some college': 3,
'associate\'s degree': 4,
'bachelor\'s degree': 5,
'master\'s degree': 6
}
exams['education_numeric'] = exams['parental_level_of_education'].replace(education_map)
# Run a linear regression using education numeric instead of parental level of education
formula = formula.replace('parental_level_of_education', 'education_numeric')
model = ols(formula, data=exams).fit()
print('\npart 3\n')
print(model.summary())

import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import numpy as np
exams = pd.read_csv('exams.csv')
#i
model = ols("Q('writing score') ~ gender + Q('race/ethnicity')", data=exams).fit()
print(model.params)

#ii
race_order = ['group A', 'group B', 'group C', 'group D', 'group E']
race_estimates = []
for race in race_order:
term = f"Q('race/ethnicity')[T.{race}]"
if term in model.params:
race_estimates.append(model.params[term])
else:
race_estimates.append(0)
plt.plot(range(5), race_estimates, 'o')
plt.xticks(range(5), race_order)
plt.show()

#iii
def func(x, a, b, c):
return a * x**2 + b * x + c
popt, pcov = curve_fit(func, np.array(range(5)), race_estimates)
x = np.linspace(-1, 5, 100)
plt.plot(range(5), race_estimates, 'o')
plt.plot(x, func(x, *popt))
plt.xticks(range(5), race_order)
plt.show()
#the fucntion is func(x, a, b, c): return a * x**2 + b * x + c

#iv
exams['race_numeric'] = exams['race/ethnicity'].replace(dict(zip(race_order, func(np.array(range(5)), *popt))))
# Run the regression in i again with race numeric
model = ols("Q('writing score') ~ gender + race_numeric", data=exams).fit()
print(model.summary()


import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pareto, norm
def simmean(n, model, n_reps=10000):
samples = np.array([model(n) for _ in range(n_reps)])
means = samples.mean(axis=1)
stds = samples.std(axis=1)
return means, stds
def simclt(n, model, mu, sigma, n_reps=10000):
means, _ = simmean(n, model, n_reps)
return np.sqrt(n) * (means - mu) / sigma
#i
model = lambda dim: np.random.default_rng(seed=313).exponential(1, dim)
means, stds = simmean(10, model)
plt.hist(means, density=True)
plt.title('Histogram of empirical means for exponential distribution')
plt.xlabel('Empirical mean')
plt.ylabel('Density')
plt.show()
#ii
samples = simclt(10, model, 1, 1)
plt.hist(samples, density=True)
x = np.linspace(-4, 4, 100)
plt.plot(x,norm.pdf(x))
plt.title('Histogram of samples from standard normal distribution')
plt.xlabel('Sample value')
plt.ylabel('Density')
plt.show()
#iii
b = 3
model = lambda dim: pareto.rvs(b, size=dim)
mu = b / (b - 1)
sigma = np.sqrt(b / ((b - 1)**2 * (b - 2)))
for n in [10, 100, 1000]:
samples = simclt(n,model,mu,sigma)
plt.hist(samples,density=True)
x = np.linspace(-4,4,100)
plt.plot(x,norm.pdf(x))
plt.title(f'Histogram of samples from standard normal distribution for Pareto distribution (n={n})')
plt.xlabel('Sample value')
plt.ylabel('Density')
plt.show()
# Extend the exponential analysis to n = 10 and n = 1000
model = lambda dim: np.random.default_rng(seed=313).exponential(1,dim)
for n in [10,1000]:
samples=simclt(n,model,mu,sigma)
plt.hist(samples,density=True)
x=np.linspace(-4,4,100)
plt.plot(x,norm.pdf(x))
plt.title(f'Histogram of samples from standard normal distribution for exponential distribution (n={n})')
plt.xlabel('Sample value')
plt.ylabel('Density')
plt.show()

import numpy as np
from scipy.stats import gumbel_r
import matplotlib.pyplot as plt
#i
def simmax(n, rng):
# Simulate n observations from a standard exponential distribution
sample = rng.exponential(size=n)
# Find and return the maximum of the observations
return np.max(sample)
#ii, iii
def simmaxs(n, n_reps, rng):
# Simulate n_reps independent simulations of the maximum
maxima = np.array([simmax(n, rng) for _ in range(n_reps)])
# Return an array with n_reps independent simulations of the maximum
return maxima
# Set the random number generator with seed 313
rng = np.random.default_rng(seed=313)
# Simulate the maximum of n=1000 exponentials using simmax
n = 1000
max_1000 = simmax(n, rng)
print(f"Maximum of {n} exponentials: {max_1000}")
# Simulate n_reps=10000 independent simulations of the maximum using simmaxs
n_reps = 10000
maxima = simmaxs(n, n_reps, rng)
# Make a histogram of “maxima-log(n)”, where n=100 and n_reps=10000.
n = 100
plt.hist(maxima - np.log(n), density=True, bins=30)
# Plot the standard Gumbel distribution on top of the histogram.
x = np.linspace(gumbel_r.ppf(0.01), gumbel_r.ppf(0.99), 100)
plt.plot(x, gumbel_r.pdf(x))
# Add title and x and y labels to the plot
plt.title(f"Histogram of maxima-log({n})")
plt.xlabel("Maxima-log(n)")
plt.ylabel("Density")
plt.show()
# Make similar plots for n=1000 and n=10000.
for n in [1000, 10000]:
maxima = simmaxs(n, n_reps, rng)
plt.hist(maxima - np.log(n), density=True, bins=30)
plt.plot(x, gumbel_r.pdf(x))
# Add title and x and y labels to the plot
plt.title(f"Histogram of maxima-log({n})")
plt.xlabel("Maxima-log(n)")
plt.ylabel("Density")
plt.show()

import numpy as np
from scipy.stats import cauchy
import matplotlib.pyplot as plt
#i
n = 100
n_reps = 10000
means = np.array([np.mean(cauchy.rvs(size=n)) for _ in range(n_reps)])
# Make a histogram of the means with 100 bins and restrict it to the range (-50, 50).
plt.hist(means, density=True, bins=100, range=(-50, 50))
# Add title and x and y labels to the plot
plt.title(f"Histogram of sample means for n={n}")
plt.xlabel("Sample mean")
plt.ylabel("Density")
plt.show()
#ii
def simcauchy(n, n_reps):
means = np.array([np.mean(cauchy.rvs(size=n)) for _ in range(n_reps)])
return means
# Make three histograms for n=10, n=100 and n=10,000.
for n in [10, 100, 10000]:
means = simcauchy(n, n_reps)
plt.hist(means, density=True, bins=100, range=(-50, 50))
# Add title and x and y labels to the plot
plt.title(f"Histogram of sample means for n={n}")
plt.xlabel("Sample mean")
plt.ylabel("Density")
plt.show()
#iii
x = np.linspace(-50, 50, 1000)
for n in [10, 100, 10000]:
means = simcauchy(n, n_reps)
plt.hist(means, density=True, bins=100, range=(-50, 50))
plt.plot(x, cauchy.pdf(x))
# Add title and x and y labels to the plot
plt.title(f"Histogram of sample means for n={n} with standard Cauchy ")
plt.xlabel("Sample mean")
plt.ylabel("Density")
plt.show()

#iv
import numpy as np
from scipy.stats import cauchy, norm
import matplotlib.pyplot as plt
def simcauchy(n, n_reps):
means = np.array([np.mean(cauchy.rvs(size=n)) for _ in range(n_reps)])
return means
n_reps = 10000
for n in [10, 100, 1000, 10000]:
means = simcauchy(n, n_reps)
plt.hist(means, density=True, bins=100, range=(-50, 50))
# Plot a standard normal distribution for comparison
x = np.linspace(-5, 5, 1000)
plt.plot(x, norm.pdf(x))
plt.title(f"Histogram of sample means for n={n}")
plt.xlabel("Sample mean")
plt.ylabel("Density")
plt.show()