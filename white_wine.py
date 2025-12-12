import pandas as pd
import numpy as np
from IPython.display import display
import visuals as vs
import matplotlib.pyplot as plt
import seaborn as sns
from time import time
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.metrics import fbeta_score,accuracy_score,make_scorer
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier


#read the data
data=pd.read_csv("winequality-white.csv",sep=";")
'''
#display the first five elements
print(data.head(n=5))

#seeing if any col is empty
print(data.isnull().any())
'''
n_wines=data.shape[0] #for dataframe .shape returns a tuple of (row,col)
#print ("total wines: ",n_wines)

#wine quality>6
quality_above_6=data.loc[(data['quality']>6)]
n_above_6=quality_above_6.shape[0]
#print("wines with quality>6: ",n_above_6)

#wine quality<5
quality_below_5=data.loc[(data['quality']<5)]
n_below_5=quality_below_5.shape[0]
#print("wines with quality<5: ",n_below_5)

#wine quality>5 & wine quality<6
quality_between_5=data.loc[(data['quality']>=5)&(data['quality']<=6)]
n_between_5=quality_between_5.shape[0]
#print("total wines inbetween 5: ",n_between_5)

#print(np.round(data.describe()))    #describe the data

#detecting outliers using Tukey's mehod
#split the data into 4 quarters
#subtract the last quartile(75%) from the first(25%) quartile to get interquartile range
#any point that lies beyond 1.5 times interquartile range is outlier
#select and remove that data point
outlier=[]
for feature in data.keys():
    Q1=np.percentile(data[feature],q=25)
    Q3=np.percentile(data[feature],q=75)

    interquartile_range=Q3-Q1
    step=1.5*interquartile_range

    #display the outliers
    #print(f"outliers of the features:\n {feature}")
    condition=data[~((data[feature]>=Q1-step)&(data[feature]<=Q3+step))]
    #print(condition)
    outlier.extend(list(condition.index))
    
#remove the outliers from the data
good_data=data.drop(data.index[outlier]).reset_index(drop=True)

#using machine learning to predict quality of wine
#convert regression problem to classification problem
#create feature set and target label

#define splits for category, 1-4=poor, 5-6=average, 7-10=great
bins=[1,4,6,10]
#0 for low quality,1 for avg,2 for great
quality_labels=[0,1,2]
data['quality_categorical']=pd.cut(data['quality'],bins=bins,labels=quality_labels,include_lowest=True)
#display(data.head(n=2))

#split the data into features and target label
quality_raw=data['quality_categorical']
feature_raw=data.drop(['quality','quality_categorical'],axis=1)

#shuffle the split data into train test subset
x_train,x_test,y_train,y_test=train_test_split(feature_raw,quality_raw,test_size=0.2,random_state=0)

#show the splits
#print(f"training set: {format(x_train.shape[0])}")
#print(f"testing split: {format(x_test.shape[0])}")

#create a training and predicitng pipeline
def train_predict_evaluate(learner,sample_size,x_train,y_train,x_test,y_test):
    '''
    inputs:
        -learner: the learning algorithm to be trained and predicted on
        -sample_size: the size of samples(number) to be drawn from the training set
        -x_train: features set 
        -y_train: quality training set 
        -x_test: feature testing set
        -y_test: quality testing set
    '''
    results={}
    start=time() #get the time when training started
    learner=learner.fit(x_train[:sample_size],y_train[:sample_size]) #train the model for {0--sample size) data
    end=time() #get the time when training finished

    #calculate the training time
    results['train_time']=end - start
    '''
    get the predictions on the first 300 training samples(x_train)
    and also on the first test set(x_test) using .predict()
    '''
    start=time() 
    predictions_train=learner.predict(x_train[:300])
    predictions_test=learner.predict(x_test)
    end=time()

    #predictions time
    results['pred_time']=end - start

    #compute the accuracy on first 300 samples
    results['acc_train']=accuracy_score(y_train[:300],predictions_train)
    #compute the accuracy on test set
    results['acc_test']=accuracy_score(y_test,predictions_test)

    #compute F1-score on the first 300 training samples using fbeta_score()
    results['f_train']=fbeta_score(y_train[:300],predictions_train,beta=0.5,average="micro")
    #compute the F1-score on the test set which is y_test
    results['f_test']=fbeta_score(y_test,predictions_test,beta=0.5,average="micro")

    print(f"{format(learner.__class__.__name__)} trained on {sample_size} samples")

    return results

'''
clf_A=GaussianNB()
clf_B=DecisionTreeClassifier(max_depth=None, random_state=None)
clf_C=RandomForestClassifier(max_depth=None, random_state=None)

samples_100=len(y_train)
samples_10=int(len(y_train)*10/100)
samples_1=int(len(y_train)*1/100)

#collect the results on learner
results={}
for clf in [clf_A,clf_B,clf_C]:
    clf_name=clf.__class__.__name__
    results[clf_name]={}
    for i,samples in enumerate([samples_1,samples_10,samples_100]):
        results[clf_name][i]=\
            train_predict_evaluate(clf,samples,x_train,y_train,x_test,y_test)

print(results)

#some features in supervised learning on a dateset are more important than others by providing more predictive power
#focusing on the relationship bw few crucial features and target label, we simplify our understancing of the phenomenon
model=RandomForestClassifier(max_depth=None, random_state=None)

#train the supervised model on the training set using .fit()
model=model.fit(x_train,y_train)

#extrach the important features
importances=model.feature_importances_
print(x_train.columns)
print("importances: ",importances)
'''

#hyperparameter tuning using GridSearchCV
clf=RandomForestClassifier(max_depth=None,random_state=None)
#create the parameters or base_estimators list you wish to tune,using a dict if needed
#EXAMPLE: parameters={'parameter_1':[value1,value2],'parameter_2':[value1,value2]}

'''
n_estimators: number of trees in the forest
max_features: no. of features to conside when looking for the best split
max_depth: maximum depth of the tree
'''
parameters={'n_estimators':[10,20,30], 'max_features':[3,4,5,None], 'max_depth':[5,6,7,None]}
#make an fbeta_score object using make_scorer()
scorer=make_scorer(fbeta_score,beta=0.5,average="micro")
#perform grid search on the classifier using scorer as the scoring method using GridSearchCV()
grid_obj=GridSearchCV(clf,parameters,scoring=scorer)
#fit the grid search object to train data and find the optimal parameters using fit()
grid_fit=grid_obj.fit(x_train,y_train)
#get the estimator
best_clf=grid_fit.best_estimator_

#display the best parameters found
print(f"Best parameters found: {grid_fit.best_params_}")

#make predictions using the unoptimized model
predictions=(clf.fit(x_train,y_train)).predict(x_test)
best_predictions=best_clf.predict(x_test)

#report the before and after scores
print("UNOPTIMIZED MODEL: ")
print("Accuracy score on testing data: {:.4f}".format(accuracy_score(y_test,predictions)))
print("F_score on testing data: {:.4f}".format(fbeta_score(y_test,predictions,beta=0.5,average="micro")))
print("\nOPTIMIZED MODEL: ")
print(best_clf)
print("\nFinl accuracy score on testing data: {:.4f}".format(accuracy_score(y_test,best_predictions)))
print("Final F_score on the testing data: {:.4f}".format(fbeta_score(y_test,best_predictions,beta=0.5,average="micro")))