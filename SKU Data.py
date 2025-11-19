# AIC values
print(f'Poisson AIC: {poisson_model.aic}')
print(f'Negative Binomial AIC: {nb_model.aic}')
# Split into train/test sets
train = data.sample(frac=0.8, random_state=1)
test = data.drop(train.index)
# Fit models on training data
poisson_train = smf.glm('returns ~ week + SKU', data=train,
family=sm.families.Poisson()).fit()
nb_train = smf.glm('returns ~ week + SKU', data=train,
family=sm.families.NegativeBinomial()).fit()
# Predict on test data
poisson_pred = poisson_train.predict(test)
nb_pred = nb_train.predict(test)
# Calculate RMSE
poisson_rmse = sqrt(mean_squared_error(test['returns'], poisson_pred))
nb_rmse = sqrt(mean_squared_error(test['returns'], nb_pred))
print(f'Poisson RMSE: {poisson_rmse}')
print(f'Negative Binomial RMSE: {nb_rmse}')
