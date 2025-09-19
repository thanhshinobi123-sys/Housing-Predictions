# improt lir for analysis|
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns

# import lir for model building
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score

df = pd.read_csv('BostonHousing.csv')
df.head()

# List tên cột mới
new_column_names = [
    "crime_Rate",
    "zoned_Land",
    "industrial_Acres",
    "river_Proximity",
    "nitric_Oxides",
    "rooms_per_dwelling",
    "age_of_home",
    "employment_Distance",
    "highway_Accessibility",
    "property_Tax_Rate",
    "pupil_teacher_ratio",
    "black_Residents_Rate",
    "lower_Status_Population",
    "median_Home_Value"

]

# Đổi tên cột dữ liệu
df1 = pd.DataFrame()
for a , b in zip(new_column_names , df.columns):
  df1[a.lower()] = df[b]
  df.drop(columns=b , inplace=True)

print(df1.head())

# xem thông tin tổng quan dữ liệu
df1.info()
print()

# Kiểm tra dữ liệu bị thiếu
print("=== Ktra DL bi thieu ===\n")
print(df1.isnull().sum())
print()

# Kiểm tra dữ liệu bị lặp lại
print("=== Ktra DL bi lap lai ===") 
print(df1.duplicated().sum())
print()

# Histogram cho các cột số
df1.hist(bins=20, figsize=(14,10), color='skyblue')
plt.show()

# Vẽ histogram cho giá nhà trung bình
plt.figure(figsize=(8, 6))
sns.histplot(df1['median_home_value'], bins=30, kde=True)
plt.title('Phân phối của Giá Nhà Trung Bình')
plt.xlabel('Giá Nhà Trung Bình (nghìn USD)')
plt.ylabel('Tần suất')
plt.show()

# Vẽ scatter plot giữa giá nhà và số phòng
plt.figure(figsize=(8, 6))
sns.scatterplot(x='rooms_per_dwelling', y='median_home_value', data=df1)
plt.title('Số Phòng và Giá Nhà Trung Bình')
plt.xlabel('Số Phòng Trung Bình')
plt.ylabel('Giá Nhà Trung Bình (nghìn USD)')
plt.show()

# Ma trận tương quan
plt.figure(figsize=(12, 8))
corr_matrix = df1.corr()
sns.heatmap(corr_matrix, annot=True, cmap='RdBu', fmt='.2f')
plt.title('Ma Trận Tương Quan')
plt.show()

# Vẽ biểu đồ boxplot cho giá nhà dựa trên vị trí gần sông
plt.figure(figsize=(8, 6))
sns.boxplot(x='river_proximity', y='median_home_value', data=df1)
plt.title('Giá Nhà Dựa Trên Vị Trí Gần Sông')
plt.xlabel('Gần Sông (1: Có, 0: Không)')
plt.ylabel('Giá Nhà Trung Bình (nghìn USD)')
plt.show()

X = df1.iloc[:, 0:13].values
y = df1.iloc[:, 13].values.reshape(-1,1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Shape of X_train: ",X_train.shape)
print("Shape of X_test: ", X_test.shape)
print("Shape of y_train: ",y_train.shape)
print("Shape of y_test",y_test.shape)
print()

# Xây dựng mô hình Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

# Predicting Cross Validation Score the Test set results
cv_linear = cross_val_score(estimator = model, X = X_train, y = y_train, cv = 10)

# Predicting R2 Score the Train set results
y_pred_linear_train = model.predict(X_train)
r2_score_linear_train = r2_score(y_train, y_pred_linear_train)

# Predicting R2 Score the Test set results
y_pred_linear_test = model.predict(X_test)
r2_score_linear_test = r2_score(y_test, y_pred_linear_test)

# Predicting RMSE the Test set results
rmse_linear = (np.sqrt(mean_squared_error(y_test, y_pred_linear_test)))
print("Cross Validation Score: ", cv_linear.mean())
print('R2_score (train): ', r2_score_linear_train)
print('R2_score (test): ', r2_score_linear_test)
print("RMSE: ", rmse_linear)