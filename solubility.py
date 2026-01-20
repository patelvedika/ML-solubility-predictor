import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
df= pd.read_csv('dataset.csv')

y= df['logS']
x = df.drop('logS', axis=1)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=100)
lr = LinearRegression()
lr.fit(x_train, y_train)

y_train_pred = lr.predict(x_train) 
y_test_pred = lr.predict(x_test)

'model preformace see how well the model is doing'
'despersion low = good'
lr_train_mse = mean_squared_error(y_train, y_train_pred)
lr_train_r2 = r2_score(y_train, y_train_pred)
'r2 closer to 1 = good'
lr_test_mse = mean_squared_error(y_test, y_test_pred)
lr_test_r2 = r2_score(y_test, y_test_pred)

print("r2 train:", lr_train_r2)
print("r2 test:", lr_test_r2)

lr_res = pd.DataFrame(['Linear Regression', lr_train_mse, lr_train_r2, lr_test_mse, lr_test_r2]).transpose()

lr_res.columns = ['Model', 'Train MSE', 'Train R2', 'Test MSE', 'Test R2']
print(lr_res)




