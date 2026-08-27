import numpy as np 
import pandas as pd
import matplotlib.pyplot as pit 
import sys

# sys.argv
# When you run python automl.py Data.csv classification in the terminal, Python automatically stores everything you typed as a list:
print("only put the datasets whose last col is the target data to predict ")

print("Usage: python automl.py <dataset.csv> <classification|regression|clustering>")

if len(sys.argv )!= 3:
    print("enter in this format :Usage: python automl.py <dataset.csv> <classification|regression|clustering>")
    sys.exit(1)
if sys.argv[2].lower()not in ["classification","regression","clustering"]:
    print("enter in this format :Usage: python automl.py <dataset.csv> <classification|regression|clustering>")
    sys.exit(1)

filepath=sys.argv[1]
task = sys.argv[2].lower()
dataset = pd.read_csv(filepath)

# print the first five rows
print(dataset.head())


# removing the null values 
from sklearn.impute import SimpleImputer

# stores only the names of the columns used to fill the null values
num_cols= dataset.select_dtypes(include=[np.number]).columns
target_col= dataset.columns[-1]
cat_cols = dataset.drop(columns=[target_col]).select_dtypes(exclude=[np.number]).columns

# fill the numerical null values with col mean 
null_imputer = SimpleImputer(strategy="mean")
dataset[num_cols]=null_imputer.fit_transform(dataset[num_cols])

# fill categorical nulls with the most frequent 
if len(cat_cols)>0:
    cat_imputer = SimpleImputer(strategy="most_frequent")
    dataset[cat_cols] = cat_imputer.fit_transform(dataset[cat_cols])


# split it into x,y
# x doesnt have .values because the ct requires dataframes .values make it numpy arrays 
x=dataset.iloc[:,:-1]
y=dataset.iloc[:,-1].values

# encode y based on the task 
from sklearn.preprocessing import LabelEncoder
if task=="regression":
    if y.dtype==object:
        print("Error it is a string u have written it as regression so change the dataset or the task")
        sys.exit(1)
elif task=="classification":
    if y.dtype==object:
        le= LabelEncoder()
        y = le.fit_transform(y)

elif task=="clustering":
    y=None


# one hot encoding 
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
if len(cat_cols)>0:
    ohe = OneHotEncoder(sparse_output=False)
    ct = ColumnTransformer(transformers=[("encoder",ohe, cat_cols )], remainder="passthrough")
    x= np.array(ct.fit_transform(x))


# train test split
from sklearn.model_selection import train_test_split
if task=="clustering":
    x_train,x_test=train_test_split(x,test_size=0.2,random_state=1)
else:
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=1)

# feature scaling just scale everything
# no index needed, works for any dataset. The small effect on OneHot columns is harmless as we discussed. That's the tradeoff you make to keep the 
# code generic
from sklearn.preprocessing import StandardScaler
sc=StandardScaler()
x_train=sc.fit_transform(x_train)
x_test=sc.transform(x_test)



