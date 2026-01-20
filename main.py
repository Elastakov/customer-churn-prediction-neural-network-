#CREATING A NEURAL NETWORK MODEL TO PREDICT ON OUR CUSTOMER CHURN DATA
#THE STEPS ARE AS FOLLOWS:
#1.Import our labraries
#2.inspect and visualize our data











#solving rounding off errors
import os
from sklearn.preprocessing import StandardScaler
os.environ['TF_ENABLE_ONEDNN_OPTS']='2'
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib as mt
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split,GridSearchCV
from keras.models import Sequential

from keras.optimizers import Adam
import keras as keras
from keras.metrics import categorical_accuracy

from scikeras.wrappers import KerasClassifier
from keras.layers import Dense,Activation,Input
print(keras.__version__)

#Read our data
train_data=pd.read_csv('Churn Modeling.csv')
print(train_data.describe)
#checking missing values
print(train_data.isnull().sum())
#no missing values

#cheking for imbalance in our data
print(train_data.Exited.value_counts()) #There is imbalance hence i will use hybrid which consist both smote and undersampling

train,churn=train_data.drop(columns=['Exited','Surname']),train_
#scaling our numerical data for our model optimization
num_data=train.drop(columns=['Gender','Geography','CustomerId','RowNumber'])
scaler= StandardScaler()
scaled_num_data=scaler.fit_transform(num_data)
scaled_num_dataa=pd.DataFrame(scaled_num_data,index=num_data.index)
print(scaled_num_dataa.info)

#Converting categorical data to floats for our model to understand it
cat_data=pd.get_dummies(train[['Gender','Geography']])
#cat_data=cat_data.astype(int)
#combinining categorical and numerical data
full_train_Data=pd.concat([scaled_num_dataa,cat_data],axis=1)
print(full_train_Data.info())
full_train_Data.columns=full_train_Data.columns.astype(str)
#splitting our data for training and validation
train_x,val_x,train_y,val_y=train_test_split(full_train_Data,churn,random_state=42,test_size=0.2)
def create_model():
    model=Sequential([Input(shape=(13,))])
    #input layer
    model.add(Dense(units=32,activation='relu'))
    #Hidden layer
    model.add(Dense(units=16,activation="relu"))
    #Output_layer
    model.add(Dense(units=1,activation='sigmoid'))
    #compile our model
    model.compile(optimizer=Adam(learning_rate=0.0001),loss='crossentropy',metrics=['categorical_accuracy',"AUC"])
    return model
new_model=KerasClassifier(model=create_model(),
                          epochs=50,batch_size=20,verbose=2)
pipeline=Pipeline([('smote',SMOTE(random_state=42)),
                   ('under_sample',RandomUnderSampler(random_state=42)),
                   ('model',new_model)])
val_data=(val_x,val_y)
pipeline.fit(train_x,train_y,model__validation_data=val_data)