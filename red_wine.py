import numpy as np
import pandas as pd
from IPython.display import display
import visuals as vs
import matplotlib.pyplot as plt
import seaborn as sns
from time import time

#load redwine dataset
data=pd.read_csv("winequality-red.csv",sep=';')
'''
#display the first five records
display(data.head(n=5))


#seeing if any column is empty
print(data.isnull().any())
'''
#wines with rating>7 are very good quality
#wines with rating==5 or 6 are average
#wines with rating<5 are not good quality
n_wines=data.shape[0]

#number of wines with quality rating above 6
quality_above_6=data.loc[(data['quality']>6)]
n_above_6=quality_above_6.shape[0]

#no. of wines with quality rating below 5
quality_below_5=data.loc[(data['quality']<5)]
n_below_5=quality_below_5.shape[0]

#no.of wines with quality rating bw 5 and 6
quality_between_5=data.loc[(data['quality']>=5)&(data['quality']<=6)]
n_between_5=quality_between_5.shape[0]

#percentage of wine with quality rating above 6
greater_percent=n_above_6*100/n_wines

'''
#print results
print("Total NO. of wines data: ",n_wines)
print(f"Wines with rating 7 and above: {n_above_6}")
print(f"Wines with rating less than 5: {n_below_5}")
print(f"Wines with rating 5 and 6: {n_between_5}")
print(f"percentage of wines with quality 7 and above: {greater_percent}")

#some more additional data analysis
display(np.round(data.describe()))


#plotting relationships
pd.plotting.scatter_matrix(data, alpha=0.3, figsize=(40, 40), diagonal='kde')
plt.tight_layout()
plt.show()

#plotting a heat map of correlation bw features to better understand relationship
correlation=data.corr()
#display(correlation)
plt.figure(figsize=(14,14))
heatmap=sns.heatmap(correlation,annot=True,linewidths=0,vmin=-1,cmap="RdBu_r")
plt.tight_layout()
plt.show()

#visualize the correlation bw pH and fixed acidity
#create a new dataframe containing only pH and fixed acidity columns to visualize their co-relation
fixedAcidity_pH=data[['pH','fixed acidity']]
#Initialize a joint-grid with dataframe,using seaborn lib
gridA=sns.JointGrid(x='fixed acidity',y='pH',data=fixedAcidity_pH,height=2)
#draw a regression plot in the grid
gridA=gridA.plot_joint(sns.regplot,scatter_kws={"s":10})
#draw a distribution plot in the same grid
gridA=gridA.plot_marginals(sns.histplot,kde=True)
plt.tight_layout()
plt.show()

#fixed acidity vs citric acid
fixedAcidity_citricAcid=data[['citric acid','fixed acidity']]
g=sns.JointGrid(x="fixed acidity",y="citric acid",data=fixedAcidity_citricAcid,height=6)
g=g.plot_joint(sns.regplot,scatter_kws={"s":10})
g=g.plot_marginals(sns.histplot,kde=True)
plt.tight_layout()
plt.show()

#volatile acidity vs Quality
fig,axs=plt.subplots(ncols=1,figsize=(10,6))
volatileAcidity_quality=data[['volatile acidity','quality']]
sns.barplot(x='quality',y='volatile acidity',data=volatileAcidity_quality,ax=axs)
plt.title('quality VS volatile acidity')
plt.tight_layout()
plt.show()
plt.gcf().clear()

#alcohol vs quality
alcohol_quality=data[['alcohol','quality']]
fig,axs=plt.subplots(ncols=1,figsize=(10,6))
sns.barplot(x='quality',y='alcohol',data=alcohol_quality,ax=axs)
plt.title("quality vs alcohol")
plt.tight_layout()
plt.show()
plt.gcf().clear()
'''
#detecting outliers using Tukey's methos
#split the data into 4 quarter(25% each)
#subtract the third quartile(75%-100%) from zero quartile(0%-25%)
#remaining(50%) is interquartile range(IQR)
#any point that lies beyond 1.5 times IQR is outlier
#select the indices for data points to remove
outlier=[]
for feature in data.keys():
    Q1=np.percentile(data[feature],q=25)

    Q3=np.percentile(data[feature],q=75)

    interquartile_range=Q3-Q1
    step=1.5*interquartile_range

    #display the outlier
    print(f"Data points considered outlier for the feature:{feature}")
    condition=data[~((data[feature]>=Q1-step)&(data[feature]<=Q3+step))]
    print(condition)
    outlier.extend(list(condition.index))

#remove the outliers 
good_data=data.drop(data.index[outlier]).reset_index(drop=True)

#using machine learning to predict quality of wine
#part 2
#convert regression problem to classification problem
#create feature set and target label

#define splits for category, 1-4=poor quality, 5-6=average, 7-10=great
bins=[1,4,6,10]
#0 for low quality,1 for avg, 2 for great quality
quality_labels=[0,1,2]
data['quality_categorical']=pd.cut(data['quality'],bins=bins,labels=quality_labels,include_lowest=True)

#display the first 2 columns
display(data.head(n=2))

#split the data into features and target label
quality_raw=data['quality_categorical']
feature_raw=data.drop(['quality','quality_categorical'],axis=1)

#shuffle and split data into train test subset
from sklearn.model_selection import train_test_split

#split the features and income data into train and test set
x_train,x_test,y_train,y_test=train_test_split(feature_raw,
                                                quality_raw,
                                                test_size=0.2,
                                                random_state=0)
#show the results of split
print(f"training set{format(x_train.shape[0])}")
print(f"testing split{format(x_test.shape[0])}")

#creating a training and predicting pipeline
from sklearn.metrics import fbeta_score,accuracy_score
def train_predict_evaluate(learner,sample_size,x_train,y_train,x_test,y_test):
    '''
    inputs:
        -learner: the learning algo to be trained and predicted on
        -sample_size: the size of samples(number) to be drawn from training set 
        -x_train: features training set 
        -y_train: quality training set 
        -x_test: features testing set 
        y_test: quality testing set
    '''
    results={}
    '''
    fit/train the learner to the training data using slicing with 'sample_size'
    using .fit(training_features[:],training_labels[:])
    '''
    start=time() #get the start time of training
    learner=learner.fit(x_train[:sample_size],y_train[:sample_size]) #train the model
    end=time() #get the end time of training

    #calculate the training time
    results['train_time']=end-start

    '''
    geth the predictions on the first 300 training samples(x_train),
    and also predictions on the test set(x_test) using .predict()
    '''
    start=time() #get start time
    predictions_train=learner.predict(x_train[:300])
    predictions_test=learner.predict(x_test)
    end=time() #get end time

    #calculate the total prediciotn time
    results['pred_time']=end-start

    #compute the accuracy on the first 300 training samples which is y_train[:300]
    results['acc_train']=accuracy_score(y_train[:300],predictions_train)

    #compute accuracy on the test set using accuracy_score()
    results['acc_test']=accuracy_score(y_test,predictions_test)

    #compute F1-score on the first 300 training sammples using fbeta_score()
    results['f_train']=fbeta_score(y_train[:300],predictions_train,beta=0.5,average='micro')

    #compute F1-score on the test set which is y_test
    results['f_test']=fbeta_score(y_test,predictions_test,beta=0.5,average='micro')

    #success
    print(f"{format(learner.__class__.__name__)} trained on {sample_size} samples")

    #return results
    return results

#import three supervised learning classification models
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

#initialize the three models
clf_A=GaussianNB()
clf_B=DecisionTreeClassifier(max_depth=None, random_state=None)
clf_C=RandomForestClassifier(max_depth=None, random_state=None)

#calculate the no of samples for 1%,10%,100% of training data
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

#print(results)
#print(results)

#run metrics visualization for three supervised learning model chose
#vs.visualize_classification_performance(results)

#some features in supervised learning on a dataset are more important than others by providing more predictive power
#focusing on the relationship bw few crucial features and target label, we simplify our understanding of the phenomenon

model=RandomForestClassifier(max_depth=None, random_state=None)

#train the supervised model on the training set using .fit(x_train,y_train)
model=model.fit(x_train,y_train)

#extract the feature importance using .feature_importances_
importances=model.feature_importances_

print(x_train.columns)
print(importances)

#plot
#vs.feature_plot(importances,x_train,y_train)

#Hyperparameter tuning using GridSearchCV
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import make_scorer

#initialize the classifier
clf=RandomForestClassifier(max_depth=None,random_state=None)
#create the parameters or base_estimators list you wish to tune,using a dictionary if needed
#EXAMPLE: parameters={'parameter_1':[value1,value2],'parameter_2':[value1,value2]}

'''
n_estimators:Number of trees in the forest 
max_features: no. of features to consider when looking for the best split
max_depth: maximum depth of the tree
'''
parameters={'n_estimators':[10,20,30],'max_features':[3,4,5,None],'max_depth':[5,6,7,None]}

#make an fbeta_score scoring object using make_scorer()
scorer=make_scorer(fbeta_score,beta=0.5,average="micro")

#perform grid seatch on the classifier using scorer as the scoring method using GridSearchCV()
grid_obj=GridSearchCV(clf,parameters,scoring=scorer)

#fit the frid saerch object to train data and find the optimal parameters using fit()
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
print("F-score on testing data:{:.4f}".format(fbeta_score(y_test,predictions,beta=0.5,average="micro")))
print("\nOPTIMIZED MODEL: ")
print(best_clf)
print("\nFinal accuracy score on testing data:{:.4f}".format(accuracy_score(y_test,best_predictions)))
print("Final F-score on the testing data:{:.4f}".format(fbeta_score(y_test,best_predictions,beta=0.5,average="micro")))
