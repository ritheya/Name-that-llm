import pandas as pd
train=pd.read_csv('train.csv')
# print(train.head())
# print(train.shape)
# print(train.columns)
# train.info()
# print(train.describe())
# print(train['model'].value_counts())
# print(train['model'].nunique())
# print(train.isnull().sum())
# print(train['id'].nunique())
# train['text_length']=train['text'].str.len()
# print(train.groupby('model')['text_length'].mean().sort_values(ascending=False))
# import matplotlib.pyplot as plt
# train['text_length']=train['text'].str.len()
# avg=train.groupby('model')['text_length'].mean()
# print(avg)
# we have used pandas+matlab we use this sytntax to create barchart
# avg.plot(kind='bar')
# plt.xlabel("LLM model")
# plt.ylabel("Average character")
# plt.title("Average text length by llm")
# # plt.xticks(rotation=90)
# plt.tight_layout()
# plt.savefig("llm_bar_pic.png")
# plt.show()
# ----- the avg response length usually has similar lengths so we need to caluculate how the response spread out-------
# train.boxplot(column='text_length' ,by='model',figsize=(14,6) )
# plt.title("Text Length Distribution by LLM")
# plt.xlabel("LLM Model")
# plt.ylabel("Number of Characters")
# plt.xticks(rotation=90)
# plt.tight_layout()
# plt.show()
# features
# 1
train['word_count']=train['text'].str.split().str.len()
# print(train[['text','word_count']].head())
# 2
train['sentence_count']=(train['text'].str.count(r'[.!?]'))
# print(train[['text','sentence_count','word_count']].head())
# 3
avg_word=train.groupby('model')['word_count'].mean()
print(avg_word.sort_values(ascending=False))
# 4
train['avg_wordpersente']=(train['word_count']/train['sentence_count'].replace(0,float('nan')))
print(train[['word_count','sentence_count','avg_wordpersente']].head())
print(train.groupby('model')['avg_wordpersente'].mean())
print(train[train['sentence_count']==0][['text','word_count','sentence_count']])
print(train['avg_wordpersente'].isnull().sum())
# 5
train['punctuation_count']=train['text'].str.count(r"""[,;:!?$"'()\[\]{}\/\\&%\-]""")
print(train['punctuation_count'].head())
print(train.groupby('model')['punctuation_count'].mean())
# 6 unique words
train['uniquewords_count']=train['text'].apply(lambda text:len(set(text.split())))
print(train['uniquewords_count'].head())
print(train.groupby('model')['uniquewords_count'].mean().sort_values(ascending=False))
# 7
train['vocablary_count']=(train['uniquewords_count']/train['word_count'])
print(train[['text','word_count','vocablary_count']].head())
print(train.groupby('model')['vocablary_count'].mean().sort_values(ascending=False))
# 8
train['text_length']=train['text'].str.len()
train['avg_word_length']=train['text_length']/train['word_count']
print(train.groupby('model')['avg_word_length'].mean().sort_values(ascending=False))
# 9
train['upper_count']=train['text'].apply(lambda text:sum(1 for char in text if char.isupper()))
print(train.groupby('model')['upper_count'].mean().sort_values(ascending=False))
# 10
train['digits']=train['text'].apply(lambda x:sum(1 for digi in x if digi.isdigit()))
print(train.groupby('model')['digits'].mean().sort_values(ascending=False))
# 11
train['newline_count']=train['text'].str.count('\n')
print(train['text'].str.count('\n').sum())
# 12
train['ques_count']=train['text'].str.count(r'[?]')
print(train.groupby('model')['ques_count'].mean().sort_values(ascending=False))
# 13
train['excla_count']=train['text'].str.count(r'[!]')
print(train.groupby('model')['excla_count'].mean().sort_values(ascending=False))
# 14
train['para_count']=train['text'].str.count(r'\n\n')
print(train.groupby('model')['para_count'].mean().sort_values(ascending=False))
# 15
stopwords={
    'the', 'is', 'am', 'are', 'was', 'were',
    'a', 'an', 'in', 'on', 'of', 'to', 'and',
    'for', 'with', 'it', 'this', 'that', 'be',
    'you', 'your', 'i', 'we', 'they', 'he', 'she'
}
train['stopwords_ratio']=train['text'].apply(lambda x :sum(1 for swords in x.lower().split() if swords in stopwords)/len(x.split()))
print(train.groupby('model')['stopwords_ratio'].mean().sort_values(ascending=False))

print(train.columns.tolist())

print(train.isnull().sum())

print(train[train['avg_wordpersente'].isnull()][
    ['text', 'word_count', 'sentence_count', 'avg_wordpersente']
])

print(train.nunique())

train=train.drop(columns=['newline_count','para_count'])
print(train)
print(train.columns.to_list())

print(train['text'].duplicated().sum())

print(train['model'].value_counts())

# making model to ready to realize X and y
x=train.drop(columns=['id','prompt_id','text','model']) #it has[row0,row1,row2]
y=train['model']
print(x.shape)
print(y.shape)
print(train['prompt_id'].nunique())
print(train['prompt_id'].head())
print(train['prompt_id'].value_counts().head(100))

# ==================================
# DATA PREPARATION FOR MACHINE LEARNING
# ==================================

from sklearn.model_selection import GroupShuffleSplit
group_splitter=GroupShuffleSplit(n_splits=1,test_size=0.20,random_state=42)
split_result=group_splitter.split(x,y,groups=train['prompt_id'])
train_idx,valid_idx=next(split_result) #train_dx=[0,2] valid[1,3]
print(len(train_idx))
print(len(valid_idx))
x_train=x.iloc[train_idx]#row0,row2
x_val=x.iloc[valid_idx]#row1,row3
y_train = y.iloc[train_idx]
y_val = y.iloc[valid_idx]
print(x_train.shape)
print(x_val.shape)
print(y_train.shape)
print(y_val.shape)
# to check prompt leak
train_group=train['prompt_id'].iloc[train_idx]
val_group=train['prompt_id'].iloc[valid_idx]
print(set(train_group) & set(val_group))
from sklearn.impute import SimpleImputer
imputer=SimpleImputer(strategy='median')
imputer.fit(x_train)
print(imputer.statistics_)
x_train_imputed=imputer.transform(x_train)
x_val_imputed = imputer.transform(x_val)
import numpy as np
print(np.isnan(x_train_imputed).sum())
print(np.isnan(x_val_imputed).sum())
from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
# LEARN SCALE
scaler.fit(x_train_imputed) #SCALER= Z=(X-MEAN)/sd
print(scaler.mean_) #MEAN
print(scaler.scale_)#SIGMA(SD)
# TRANSFORM
x_train_scaled=scaler.transform(x_train_imputed)
x_val_scaled = scaler.transform(x_val_imputed)
print(x_train_scaled.shape)
print(x_val_scaled.shape)
# starting model preparation
# logestic regression
from sklearn.linear_model import LogisticRegression
classifier=LogisticRegression(max_iter=1000)
classifier.fit(x_train_scaled,y_train)
y_pred=classifier.predict(x_val_scaled)
print(y_pred[:10])
print(y_val.iloc[:10].tolist())
# accuracu calc with metrics
from sklearn.metrics import accuracy_score
accuracy=accuracy_score(y_val,y_pred)
print(accuracy)
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_val,y_pred)
print(cm.shape)
print(cm)
print(classifier.classes_)
cm_df=pd.DataFrame(cm,index=classifier.classes_,columns=classifier.classes_)
pd.set_option('display.max_columns',None)
pd.set_option('display.width',None)
print(cm_df)
# classification report
from sklearn.metrics import classification_report
report=classification_report(y_val,y_pred)
print(report)
baseline_accuracy=accuracy_score(y_val,y_pred)
print("Baseline Accuracy",baseline_accuracy)
# decision tree
from sklearn.tree import DecisionTreeClassifier
dt_classifier=DecisionTreeClassifier(random_state=42)
dt_classifier.fit(x_train_imputed,y_train)
print(dt_classifier)
dt_pred=dt_classifier.predict(x_val_imputed)
print(dt_pred[:10])
print(y_val.iloc[:10].tolist())
dt_accuracy=accuracy_score(y_val,dt_pred)
print('Desiciontree accuracy:',dt_accuracy) #7.89 which is worse so check overfitting
# overfitting check on train data
dt_train_pred=dt_classifier.predict(x_train_imputed)
dt_train_accuracy=accuracy_score(y_train,dt_train_pred)
print("Training accuracy:",dt_train_accuracy)
print("Validation accuracy:",dt_accuracy)
# hyperparameters check
dt_classifier_2=DecisionTreeClassifier(max_depth=5,random_state=42)
dt_classifier_2.fit(x_train_imputed,y_train)
dt_pred_2=dt_classifier_2.predict(x_val_imputed)
dt_accuracy_2=accuracy_score(y_val,dt_pred_2)
print("validation accuracy of 2nd dt:",dt_accuracy_2)
dt_train_pred_2 = dt_classifier_2.predict(x_train_imputed)
dt_train_accuracy_2 = accuracy_score(y_train, dt_train_pred_2)
print("Training Accuracy:", dt_train_accuracy_2)
dt_classifier_3 = DecisionTreeClassifier(max_depth=10,random_state=42)
dt_classifier_3.fit(x_train_imputed, y_train)
dt_pred_3 = dt_classifier_3.predict(x_val_imputed)
dt_accuracy_3 = accuracy_score(y_val, dt_pred_3)
dt_train_pred_3 = dt_classifier_3.predict(x_train_imputed)
dt_train_accuracy_3 = accuracy_score(y_train, dt_train_pred_3)
print("Training Accuracy:", dt_train_accuracy_3)
print("Validation Accuracy:", dt_accuracy_3)
dt_classifier_4=DecisionTreeClassifier(max_depth=10,min_samples_leaf=5,random_state=42)
dt_classifier_4.fit(x_train_imputed,y_train)
dt_pred_4 = dt_classifier_4.predict(x_val_imputed)
dt_accuracy_4=accuracy_score(y_val,dt_pred_4)
dt_train_pred_4 = dt_classifier_4.predict(x_train_imputed)
dt_train_accuracy_4 = accuracy_score(y_train, dt_train_pred_4)
print("Training Accuracy:", dt_train_accuracy_4)
print("Validation Accuracy:", dt_accuracy_4)
dt_classifier_5 = DecisionTreeClassifier(max_depth=15,min_samples_leaf=2,random_state=42)
dt_classifier_5.fit(x_train_imputed, y_train)
dt_pred_5 = dt_classifier_5.predict(x_val_imputed)
dt_accuracy_5 = accuracy_score(y_val, dt_pred_5)
dt_train_pred_5 = dt_classifier_5.predict(x_train_imputed)
dt_train_accuracy_5 = accuracy_score(y_train, dt_train_pred_5)
print("Training Accuracy:", dt_train_accuracy_5)
print("Validation Accuracy:", dt_accuracy_5)
# random forest
from sklearn.ensemble import RandomForestClassifier
rf_classifier=RandomForestClassifier(n_estimators=100,random_state=42)
rf_classifier.fit(x_train_imputed,y_train)
rf_pred=rf_classifier.predict(x_val_imputed)
rf_accuracy=accuracy_score(y_val,rf_pred)
print("Random Forest Validation Accuracy:", rf_accuracy)
rf_train_pred=rf_classifier.predict(x_train_imputed)
rf_train_accuracy=accuracy_score(y_train,rf_train_pred)
print('Random Forest Training Accuracy:',rf_train_accuracy)
# overfitting hp calc
rf_classifier_2 = RandomForestClassifier(n_estimators=100,max_depth=10, random_state=42)
rf_classifier_2.fit(x_train_imputed,y_train)
rf_pred_2=rf_classifier_2.predict(x_val_imputed)
rf_accuracy_2=accuracy_score(y_val,rf_pred_2)
print("Random Forest Validation Accuracy 2:", rf_accuracy_2)
rf_train_pred_2=rf_classifier_2.predict(x_train_imputed)
rf_train_accuracy_2=accuracy_score(y_train,rf_train_pred_2)
print('Random Forest Training Accuracy 2:',rf_train_accuracy_2)
rf_classifier_3= RandomForestClassifier(n_estimators=100,max_depth=10,min_samples_leaf=5,random_state=42)
rf_classifier_3.fit(x_train_imputed,y_train)
rf_pred_3=rf_classifier_3.predict(x_val_imputed)
rf_accuracy_3=accuracy_score(y_val,rf_pred_3)
print("Random Forest Validation Accuracy 3:", rf_accuracy_3)
rf_train_pred_3=rf_classifier_3.predict(x_train_imputed)
rf_train_accuracy_3=accuracy_score(y_train,rf_train_pred_3)
print('Random Forest Training Accuracy 3:',rf_train_accuracy_3)
rf_classifier_4= RandomForestClassifier(n_estimators=100,max_depth=10,min_samples_leaf=5,max_features=None,random_state=42)
rf_classifier_4.fit(x_train_imputed,y_train)
rf_pred_4=rf_classifier_4.predict(x_val_imputed)
rf_accuracy_4=accuracy_score(y_val,rf_pred_4)
print("Random Forest Validation Accuracy 4:", rf_accuracy_4)
rf_train_pred_4=rf_classifier_4.predict(x_train_imputed)
rf_train_accuracy_4=accuracy_score(y_train,rf_train_pred_4)
print('Random Forest Training Accuracy 4:',rf_train_accuracy_4)
# classification report 
rf_report=classification_report(y_val,rf_pred_3)
print(rf_report)
# gaussianNB
from sklearn.naive_bayes import GaussianNB
nb_classifier=GaussianNB()
nb_classifier.fit(x_train_imputed, y_train)
nb_pred=nb_classifier.predict(x_val_imputed)
nb_accuracy=accuracy_score(y_val,nb_pred)
print("Naive Bayes Validation Accuracy:", nb_accuracy)
nb_train_pred=nb_classifier.predict(x_train_imputed)
nb_train_accuracy=accuracy_score(y_train,nb_train_pred)
print("Naive Bayes Training Accuracy:", nb_train_accuracy)
print(classification_report(y_val,nb_pred))
# support vector machine
from sklearn.svm import SVC
svm_classifier=SVC()
svm_classifier.fit(x_train_scaled,y_train)
svm_pred=svm_classifier.predict(x_val_scaled)
svm_accuracy=accuracy_score(y_val,svm_pred)
print("Validation acuuracy of SVM:",svm_accuracy)
svm_train_pred=svm_classifier.predict(x_train_scaled)
svm_train_accuracy=accuracy_score(y_train,svm_train_pred)
print("Training acuuracy of SVM:",svm_train_accuracy)
svm_classifier_2=SVC(C=0.1)
svm_classifier_2.fit(x_train_scaled,y_train)
svm_pred_2=svm_classifier_2.predict(x_val_scaled)
svm_accuracy_2=accuracy_score(y_val,svm_pred_2)
print("Validation accuracy of svm 2:",svm_accuracy_2)
svm_train_pred_2=svm_classifier_2.predict(x_train_scaled)
svm_train_accuracy_2=accuracy_score(y_train,svm_train_pred_2)
print("Training acuuracy of SVM 2:",svm_train_accuracy_2)
svm_classifier_3 = SVC(C=10) #default kernel='rbf
svm_classifier_3.fit(x_train_scaled,y_train)
svm_pred_3=svm_classifier_3.predict(x_val_scaled)
svm_accuracy_3=accuracy_score(y_val,svm_pred_3)
print("Validation accuracy of svm 3:",svm_accuracy_3)
svm_train_pred_3=svm_classifier_3.predict(x_train_scaled)
svm_train_accuracy_3=accuracy_score(y_train,svm_train_pred_3)
print("Training acuuracy of SVM 3:",svm_train_accuracy_3)
svm_classifier_4 = SVC(C=10, kernel='linear')
svm_classifier_4.fit(x_train_scaled,y_train)
svm_pred_4=svm_classifier_4.predict(x_val_scaled)
svm_accuracy_4=accuracy_score(y_val,svm_pred_4)
print("Validation accuracy of svm 4:",svm_accuracy_4)
svm_train_pred_4=svm_classifier_4.predict(x_train_scaled)
svm_train_accuracy_4=accuracy_score(y_train,svm_train_pred_4)
print("Training acuuracy of SVM 4:",svm_train_accuracy_4)
svm_classifier_5 = SVC(C=10, kernel='poly')
svm_classifier_5.fit(x_train_scaled,y_train)
svm_pred_5=svm_classifier_5.predict(x_val_scaled)
svm_accuracy_5=accuracy_score(y_val,svm_pred_5)
print("Validation accuracy of svm 5:",svm_accuracy_5)
svm_train_pred_5=svm_classifier_5.predict(x_train_scaled)
svm_train_accuracy_5=accuracy_score(y_train,svm_train_pred_5)
print("Training acuuracy of SVM 5:",svm_train_accuracy_5)
svm_classifier_6 = SVC(C=10, kernel='rbf',gamma=0.01) #default gamma='scale'
svm_classifier_6.fit(x_train_scaled,y_train)
svm_pred_6=svm_classifier_6.predict(x_val_scaled)
svm_accuracy_6=accuracy_score(y_val,svm_pred_6)
print("Validation accuracy of svm 6:",svm_accuracy_6)
svm_train_pred_6=svm_classifier_6.predict(x_train_scaled)
svm_train_accuracy_6=accuracy_score(y_train,svm_train_pred_6)
print("Training acuuracy of SVM 6:",svm_train_accuracy_6)
svm_classifier_7 = SVC(C=10, kernel='rbf',gamma=0.001) #default gamma='scale'
svm_classifier_7.fit(x_train_scaled,y_train)
svm_pred_7=svm_classifier_7.predict(x_val_scaled)
svm_accuracy_7=accuracy_score(y_val,svm_pred_7)
print("Validation accuracy of svm 7:",svm_accuracy_7)
svm_train_pred_7=svm_classifier_7.predict(x_train_scaled)
svm_train_accuracy_7=accuracy_score(y_train,svm_train_pred_7)
print("Training acuuracy of SVM 7:",svm_train_accuracy_7)
svm_classifier_8 = SVC(C=10,kernel='rbf',gamma=0.1)
svm_classifier_8.fit(x_train_scaled, y_train)
svm_pred_8 = svm_classifier_8.predict(x_val_scaled)
svm_accuracy_8 = accuracy_score(y_val, svm_pred_8)
print("Validation accuracy of SVM 8:", svm_accuracy_8)
svm_train_pred_8 = svm_classifier_8.predict(x_train_scaled)
svm_train_accuracy_8 = accuracy_score(y_train, svm_train_pred_8)
print("Training accuracy of SVM 8:", svm_train_accuracy_8)
#vectorization
#word vectorising
from sklearn.feature_extraction.text import TfidfVectorizer
# print(train['text'].iloc[0])
tfidf=TfidfVectorizer()
text_train=train['text'].iloc[train_idx]
text_val=train['text'].iloc[valid_idx]
x_train_tfidf=tfidf.fit_transform(text_train)
x_val_tfidf=tfidf.transform(text_val)
print(x_train_tfidf.shape)
print(x_val_tfidf.shape)
tfidf_lr=LogisticRegression(max_iter=1000)
tfidf_lr.fit(x_train_tfidf,y_train)
tfidf_pred=tfidf_lr.predict(x_val_tfidf)
tfidf_accuracy = accuracy_score(y_val, tfidf_pred)
print("TF-IDF Logistic Regression Accuracy:", tfidf_accuracy)
tfidf_train_pred=tfidf_lr.predict(x_train_tfidf)
tfidf_train_accuracy = accuracy_score(y_train, tfidf_train_pred)
print("Training Accuracy:", tfidf_train_accuracy)
tfidf_lr_2 = LogisticRegression(C=0.1, max_iter=1000)
tfidf_lr_2.fit(x_train_tfidf, y_train)
tfidf_pred_2 = tfidf_lr_2.predict(x_val_tfidf)
print("Validation Accuracy:", accuracy_score(y_val, tfidf_pred_2))
tfidf_train_pred_2 = tfidf_lr_2.predict(x_train_tfidf)
print("Training Accuracy:", accuracy_score(y_train, tfidf_train_pred_2))
tfidf_lr_3 = LogisticRegression(C=10, max_iter=1000)
tfidf_lr_3.fit(x_train_tfidf, y_train)
tfidf_pred_3 = tfidf_lr_3.predict(x_val_tfidf)
print("Validation Accuracy:", accuracy_score(y_val, tfidf_pred_3)) #high val compared to others 27.78%
tfidf_train_pred_3 = tfidf_lr_3.predict(x_train_tfidf)
print("Training Accuracy:", accuracy_score(y_train, tfidf_train_pred_3))
tfidf_lr_4 = LogisticRegression(C=100, max_iter=1000)
tfidf_lr_4.fit(x_train_tfidf, y_train)
tfidf_pred_4 = tfidf_lr_4.predict(x_val_tfidf)
print("Validation Accuracy:", accuracy_score(y_val, tfidf_pred_4))
tfidf_train_pred_4 = tfidf_lr_4.predict(x_train_tfidf)
print("Training Accuracy:", accuracy_score(y_train, tfidf_train_pred_4))
print(classification_report(y_val,tfidf_pred_3))
# char vectorisation
char_tfidf=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=20000)
x_train_char=char_tfidf.fit_transform(text_train)
x_val_char=char_tfidf.transform(text_val)
print(x_train_char.shape)
print(x_val_char.shape)
char_lr=LogisticRegression(max_iter=1000)
char_lr.fit(x_train_char,y_train)
char_lr_pred=char_lr.predict(x_val_char)
char_lr_accuracy=accuracy_score(y_val,char_lr_pred)
print("Char Val accuracy:",char_lr_accuracy)
char_lr_train_pred=char_lr.predict(x_train_char)
char_lr_train_accuracy=accuracy_score(y_train,char_lr_train_pred)
print("Char Train accuracy:",char_lr_train_accuracy)
#CHAR + WORD
from scipy.sparse import hstack
x_train_combined=hstack([x_train_tfidf,x_train_char])
x_val_combined=hstack([x_val_tfidf,x_val_char])
print(x_train_combined.shape)
print(x_val_combined.shape)
combined_lr = LogisticRegression(max_iter=1000)
combined_lr.fit(x_train_combined,y_train)
combined_lr_pred=combined_lr.predict(x_val_combined)
combined_lr_accuracy=accuracy_score(y_val,combined_lr_pred)
print('Combined val accuracy:',combined_lr_accuracy)
combined_lr_train_pred=combined_lr.predict(x_train_combined)
combined_lr_train_accuracy=accuracy_score(y_train,combined_lr_train_pred)
print('Combined train accuracy:',combined_lr_train_accuracy)
combined_lr_2 = LogisticRegression(C=0.1,max_iter=1000)
combined_lr_2.fit(x_train_combined,y_train)
combined_lr_pred_2=combined_lr_2.predict(x_val_combined)
combined_lr_accuracy_2=accuracy_score(y_val,combined_lr_pred_2)
print('Combined val accuracy 2:',combined_lr_accuracy_2)
combined_lr_train_pred_2=combined_lr_2.predict(x_train_combined)
combined_lr_train_accuracy_2=accuracy_score(y_train,combined_lr_train_pred_2)
print('Combined train accuracy 2:',combined_lr_train_accuracy_2)
combined_lr_3 = LogisticRegression(C=10, max_iter=1000)
combined_lr_3.fit(x_train_combined, y_train)
combined_lr_pred_3 = combined_lr_3.predict(x_val_combined)
combined_lr_accuracy_3 = accuracy_score(y_val, combined_lr_pred_3)
print("Combined val accuracy 3:", combined_lr_accuracy_3)
combined_lr_train_pred_3 = combined_lr_3.predict(x_train_combined)
combined_lr_train_accuracy_3 = accuracy_score(y_train, combined_lr_train_pred_3)
print("Combined train accuracy 3:", combined_lr_train_accuracy_3)
combined_lr_4 = LogisticRegression(C=100, max_iter=1000)
combined_lr_4.fit(x_train_combined, y_train)
combined_lr_pred_4 = combined_lr_4.predict(x_val_combined)
combined_lr_accuracy_4 = accuracy_score(y_val, combined_lr_pred_4)
print("Combined val accuracy 4:", combined_lr_accuracy_4)
combined_lr_train_pred_4 = combined_lr_4.predict(x_train_combined)
combined_lr_train_accuracy_4 = accuracy_score(y_train, combined_lr_train_pred_4)
print("Combined train accuracy 4:", combined_lr_train_accuracy_4)
# cross validation
from sklearn.model_selection import StratifiedGroupKFold
cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
groups_train=train['prompt_id'].iloc[train_idx]
# print(groups_train.shape)
# cv_scores = []
# for fold,(train_idx_cv,valid_idx_cv) in enumerate( cv.split(x_train,y_train,groups=groups_train)):
#    text_fold_train=text_train.iloc[train_idx_cv]
#    text_fold_val=text_train.iloc[valid_idx_cv]
#    y_fold_train=y_train.iloc[train_idx_cv]
#    y_fold_val=y_train.iloc[valid_idx_cv]
#    fold_tfidf=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=20000)
#    x_fold_train=fold_tfidf.fit_transform(text_fold_train)
#    x_fold_val=fold_tfidf.transform(text_fold_val)
#    fold_model=LogisticRegression(C=100,max_iter=1000)
#    fold_model.fit(x_fold_train,y_fold_train)
#    fold_pred=fold_model.predict(x_fold_val)
#    fold_accuracy=accuracy_score(y_fold_val,fold_pred)
#    print("CV fold accuracy:",fold_accuracy)
#    cv_scores.append(fold_accuracy)
# mean_accuracy=np.mean(cv_scores)
# print("Mean of Fold accuracy",mean_accuracy)
# ####### word ########
# cv_scores2 = []
# for fold,(train_idx_cv,valid_idx_cv) in enumerate( cv.split(x_train,y_train,groups=groups_train)):
#       text_fold_train = text_train.iloc[train_idx_cv]
#       text_fold_val = text_train.iloc[valid_idx_cv]
#       y_fold_train = y_train.iloc[train_idx_cv]
#       y_fold_val = y_train.iloc[valid_idx_cv]
#       word_tfidf = TfidfVectorizer()
#       x_word_train=word_tfidf.fit_transform(text_fold_train)
#       x_word_val=word_tfidf.transform(text_fold_val)
#       word_fold_lr=LogisticRegression(C=100,max_iter=1000)
#       word_fold_lr.fit(x_word_train,y_fold_train)
#       word_fold_lr_pred=word_fold_lr.predict(x_word_val)
#       word_fold_lr_accuracy=accuracy_score(y_fold_val,word_fold_lr_pred)
#       print("Word fold accuracy:",word_fold_lr_accuracy)
#       cv_scores2.append(word_fold_lr_accuracy)
# mean2_accuracy=np.mean(cv_scores2)
# print("Mean2 of Fold accuracy:",mean2_accuracy)
# cv_scores3 = []
# for fold,(train_idx_cv,valid_idx_cv) in enumerate( cv.split(x_train,y_train,groups=groups_train)):
#       text_fold_train = text_train.iloc[train_idx_cv]
#       text_fold_val = text_train.iloc[valid_idx_cv]
#       y_fold_train = y_train.iloc[train_idx_cv]
#       y_fold_val = y_train.iloc[valid_idx_cv]
#       fold_tfidf=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=10000)
#       x_fold_train=fold_tfidf.fit_transform(text_fold_train)
#       x_fold_val=fold_tfidf.transform(text_fold_val)
#       word_tfidf = TfidfVectorizer(max_features=10000)
#       x_word_train=word_tfidf.fit_transform(text_fold_train)
#       x_word_val=word_tfidf.transform(text_fold_val)
#       x_fold_train_combined=hstack([x_fold_train,x_word_train])
#       x_fold_val_combined=hstack([x_fold_val,x_word_val])
#       combined_fold=LogisticRegression(C=10,max_iter=1000)
#       combined_fold.fit(x_fold_train_combined,y_fold_train)
#       combined_fold_pred=combined_fold.predict(x_fold_val_combined)
#       combined_fold_accuracy=accuracy_score(y_fold_val,combined_fold_pred)
#       print("Combined fold accuracy:",combined_fold_accuracy)
#       cv_scores3.append(combined_fold_accuracy)
# mean3_accuracy=np.mean(cv_scores3)
# print("Mean3 of Fold accuracy:",mean3_accuracy)
# train_scores = []
# for fold,(train_idx_cv,valid_idx_cv) in enumerate( cv.split(x_train,y_train,groups=groups_train)):
#       text_fold_train = text_train.iloc[train_idx_cv]
#       text_fold_val = text_train.iloc[valid_idx_cv]
#       y_fold_train = y_train.iloc[train_idx_cv]
#       y_fold_val = y_train.iloc[valid_idx_cv]
#       fold_tfidf=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=10000)
#       x_fold_train=fold_tfidf.fit_transform(text_fold_train)
#       x_fold_val=fold_tfidf.transform(text_fold_val)
#       word_tfidf = TfidfVectorizer(max_features=10000)
#       x_word_train=word_tfidf.fit_transform(text_fold_train)
#       x_word_val=word_tfidf.transform(text_fold_val)
#       x_fold_train_combined=hstack([x_fold_train,x_word_train])
#       x_fold_val_combined=hstack([x_fold_val,x_word_val])
#       combined_fold=LogisticRegression(C=10,max_iter=1000)
#       combined_fold.fit(x_fold_train_combined,y_fold_train)
#       combined_fold_pred=combined_fold.predict(x_fold_train_combined)
#       combined_fold_accuracy=accuracy_score(y_fold_train,combined_fold_pred)
#       print("Combined fold accuracy:",combined_fold_accuracy)
#       train_scores.append(combined_fold_accuracy)
# mean4_accuracy=np.mean(train_scores)
# print("Mean4 of Fold accuracy:",mean4_accuracy)
# # linear svc
# from sklearn.svm import LinearSVC
# svm_scores = []
# for fold,(train_idx_cv,valid_idx_cv) in enumerate( cv.split(x_train,y_train,groups=groups_train)):
#       text_fold_train = text_train.iloc[train_idx_cv]
#       text_fold_val = text_train.iloc[valid_idx_cv]
#       y_fold_train = y_train.iloc[train_idx_cv]
#       y_fold_val = y_train.iloc[valid_idx_cv]
#       fold_tfidf=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=10000)
#       x_fold_train=fold_tfidf.fit_transform(text_fold_train)
#       x_fold_val=fold_tfidf.transform(text_fold_val)
#       word_tfidf = TfidfVectorizer(max_features=10000)
#       x_word_train=word_tfidf.fit_transform(text_fold_train)
#       x_word_val=word_tfidf.transform(text_fold_val)
#       x_fold_train_combined=hstack([x_fold_train,x_word_train])
#       x_fold_val_combined=hstack([x_fold_val,x_word_val])
#       linear_svm=LinearSVC(C=1,max_iter=20000)
#       linear_svm.fit(x_fold_train_combined, y_fold_train)
#       linear_svm_pred=linear_svm.predict(x_fold_val_combined)
#       linear_svm_accuracy=accuracy_score(y_fold_val,linear_svm_pred)
#       print("SVM accuracy:",linear_svm_accuracy)
#       svm_scores.append(linear_svm_accuracy)
# mean5_accuracy=np.mean(svm_scores)
# print("Mean5 of fold accuracy:",mean5_accuracy)
# # effective hyper tuning through loop we can't need to pass diff C every time just use only this to do any values of hyperparameter
# c_values=[0.01,0.1,1,10,100]
# svm_results={c:[] for c in c_values}
# for fold,(train_idx_cv,valid_idx_cv) in enumerate( cv.split(text_train,y_train,groups=groups_train)):
#       text_fold_train=text_train.iloc[train_idx_cv]
#       text_fold_val=text_train.iloc[valid_idx_cv]
#       y_fold_train=y_train.iloc[train_idx_cv]
#       y_fold_val=y_train.iloc[valid_idx_cv]
#       char_tfidf = TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=10000)
#       x_char_train = char_tfidf.fit_transform(text_fold_train)
#       x_char_val = char_tfidf.transform(text_fold_val)
#       word_tfidf = TfidfVectorizer(max_features=10000)
#       x_word_train = word_tfidf.fit_transform(text_fold_train)
#       x_word_val = word_tfidf.transform(text_fold_val)
#       x_fold_train_combined = hstack([x_char_train, x_word_train])
#       x_fold_val_combined = hstack([x_char_val, x_word_val])
#       for c in c_values:
#             linear_svm=LinearSVC(C=c,max_iter=20000)
#             linear_svm.fit(x_fold_train_combined,y_fold_train)
#             linear_svm_pred = linear_svm.predict(x_fold_val_combined)
#             svm_accuracy = accuracy_score(y_fold_val, linear_svm_pred)
#             svm_results[c].append(svm_accuracy)
#             print("C:",c,'fold:',fold+1,"Accuracy:",svm_accuracy)
# for c in c_values:
#       mean_cv=np.mean(svm_results[c])
#       print('C:',c,'Mean CV accuracy:',mean_cv)
# # for MultinomialNB
# from sklearn.naive_bayes import MultinomialNB
# nb_results = []
# for fold,(train_idx_cv,valid_idx_cv) in enumerate( cv.split(text_train,y_train,groups=groups_train)):
#       text_fold_train=text_train.iloc[train_idx_cv]
#       text_fold_val=text_train.iloc[valid_idx_cv]
#       y_fold_train=y_train.iloc[train_idx_cv]
#       y_fold_val=y_train.iloc[valid_idx_cv]
#       char_tfidf = TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=10000)
#       x_char_train = char_tfidf.fit_transform(text_fold_train)
#       x_char_val = char_tfidf.transform(text_fold_val)
#       word_tfidf = TfidfVectorizer(max_features=10000)
#       x_word_train = word_tfidf.fit_transform(text_fold_train)
#       x_word_val = word_tfidf.transform(text_fold_val)
#       x_fold_train_combined = hstack([x_char_train, x_word_train])
#       x_fold_val_combined = hstack([x_char_val, x_word_val])
#       nb_model=MultinomialNB()
#       nb_model.fit(x_fold_train_combined,y_fold_train)
#       nb_pred = nb_model.predict(x_fold_val_combined)
#       nb_accuracy = accuracy_score(y_fold_val, nb_pred)
#       nb_results.append(nb_accuracy)
#       print("Fold:", fold + 1, "Accuracy:", nb_accuracy)
# mean_nb=np.mean(nb_results)
# print("Mean of Multinomial NB:",mean_nb)
# alpha_values = [0.01, 0.1, 0.5, 1, 2, 5, 10]
# nb_results = {alpha: [] for alpha in alpha_values}
# for fold,(train_idx_cv,valid_idx_cv) in enumerate( cv.split(text_train,y_train,groups=groups_train)):
#       text_fold_train=text_train.iloc[train_idx_cv]
#       text_fold_val=text_train.iloc[valid_idx_cv]
#       y_fold_train=y_train.iloc[train_idx_cv]
#       y_fold_val=y_train.iloc[valid_idx_cv]
#       char_tfidf = TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=10000)
#       x_char_train = char_tfidf.fit_transform(text_fold_train)
#       x_char_val = char_tfidf.transform(text_fold_val)
#       word_tfidf = TfidfVectorizer(max_features=10000)
#       x_word_train = word_tfidf.fit_transform(text_fold_train)
#       x_word_val = word_tfidf.transform(text_fold_val)
#       x_fold_train_combined = hstack([x_char_train, x_word_train])
#       x_fold_val_combined = hstack([x_char_val, x_word_val])
#       for alpha in alpha_values:
#             nb_model = MultinomialNB(alpha=alpha)
#             nb_model.fit(x_fold_train_combined, y_fold_train)
#             nb_pred = nb_model.predict(x_fold_val_combined)
#             nb_accuracy = accuracy_score(y_fold_val, nb_pred)
#             nb_results[alpha].append(nb_accuracy)
#             print("Alpha:", alpha, "Fold:", fold + 1,
#                   "Accuracy:", nb_accuracy)
# for alpha in alpha_values:
#       mean_acc=np.mean(nb_results[alpha])
#       print("Alpha:",alpha,"Mean Accuracy:",mean_acc)
# Model Evaluation
char_tfidf=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=10000)
x_char_train=char_tfidf.fit_transform(text_train)
x_char_val=char_tfidf.transform(text_val)
word_tfidf=TfidfVectorizer(max_features=10000)
x_word_train=word_tfidf.fit_transform(text_train)
x_word_val=word_tfidf.transform(text_val)
x_train_combined=hstack([x_char_train,x_word_train])
x_val_combined=hstack([x_char_val,x_word_val])
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
final_model=LogisticRegression(C=10,max_iter=1000)
final_model.fit(x_train_combined,y_train)
final_model_pred=final_model.predict(x_val_combined)
final_model_accuracy=accuracy_score(y_val,final_model_pred)
print("Validation Accuracy of final model:",final_model_accuracy)
final_model_train_pred=final_model.predict(x_train_combined)
final_model_train_accuracy=accuracy_score(y_train,final_model_train_pred)
print("Training Accuracy of final model:",final_model_train_accuracy)
# confusion matrix
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
cm=confusion_matrix(y_val,final_model_pred,labels=final_model.classes_)
disp=ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=final_model.classes_)
disp.plot(xticks_rotation='vertical',values_format='d')
plt.tight_layout()
plt.savefig('Confusion_mat_heatmap.png')
plt.show()
print(classification_report(y_val, final_model_pred, zero_division=0))
# error analysis
errors=pd.DataFrame({
    'Text':text_val.reset_index(drop=True),
    'Actual':y_val.reset_index(drop=True),
    'Predicted':final_model_pred
})
misclassified=errors[errors['Actual']!=errors['Predicted']]
print(misclassified.shape)
print(misclassified.groupby(['Actual','Predicted']).size().sort_values(ascending=False))
# exact_error=errors[(errors['Actual'] == 'gpt-5.6-sol') & (errors['Predicted'] == 'gpt-5.6-luna')][['Text', 'Actual', 'Predicted']].head(10)
# print(exact_error)
# exact_err=errors[(errors['Actual']=='gpt-5.6-luna')]['Predicted'].value_counts()
# print(exact_err)
# comb_err=misclassified.groupby(['Actual','Predicted']).size().loc[['gpt-5.6-sol','gpt-5.6-luna']]
# print(comb_err)

# text character analysis
# for words
# 1
correct=errors[errors['Actual']==errors['Predicted']]
print("Correct Predictions:")
print(correct['Text'].str.split().str.len().mean())
print("Incorrect predictions:")
print(misclassified['Text'].str.split().str.len().mean())
# 2
print("Correct median:",
      correct['Text'].str.split().str.len().median())
print("Incorrect median:",
      misclassified['Text'].str.split().str.len().median())
# 3
print("Correct standard deviation:",
      correct['Text'].str.split().str.len().std())
print("Incorrect standard deviation:",
      misclassified['Text'].str.split().str.len().std())
# sentence count
import re
correct_sent=correct['Text'].apply(lambda text:len(re.findall(r'[.!?]',text)))
incorrect_sent= misclassified['Text'].apply(lambda text: len(re.findall(r'[.!?]', text)))
print("Correct average response:",correct_sent.mean())
print("Incorrect average response:",incorrect_sent.mean())
# punctuation
correct_punct=correct['Text'].str.count(r'[.,!?;:]')
incorrect_punct= misclassified['Text'].str.count(r'[.,!?;:]')
print('Correct Punctuation:',correct_punct.mean())
print("Incorrect Punction:",incorrect_punct.mean())
# vocabulary
correct_vocab = correct['Text'].apply(lambda text: len(set(text.lower().split())) / len(text.split()))
incorrect_vocab = misclassified['Text'].apply(lambda text: len(set(text.lower().split())) / len(text.split()))
print("Correct vocabulary diversity:", correct_vocab.mean())
print("Incorrect vocabulary diversity:", incorrect_vocab.mean())
# avg word len
correct_word_length = correct['Text'].apply(lambda text: sum(len(word) for word in text.split()) / len(text.split()))
incorrect_word_length = misclassified['Text'].apply(lambda text: sum(len(word) for word in text.split()) / len(text.split()))
print("Correct average word length:", correct_word_length.mean())
print("Incorrect average word length:", incorrect_word_length.mean())
# stopword
import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words=set(stopwords.words('english'))
correct_stopword_ratio=correct['Text'].apply(lambda text:sum(words.lower() in stop_words for words in text.split())/len(text.split()))
incorrect_stopword_ratio=misclassified['Text'].apply(lambda text:sum(words.lower() in stop_words for words in text.split())/len(text.split()))
print("Correct stopword ratio:", correct_stopword_ratio.mean())
print("Incorrect stopword ratio:", incorrect_stopword_ratio.mean())
# classwise error analysis
report=classification_report(y_val,final_model_pred,output_dict=True,zero_division=0)
report_df=pd.DataFrame(report).T
class_report=report_df.loc[final_model.classes_,['precision','recall','f1-score','support']]
print(class_report.sort_values(by='recall'))
# seperate_cls
sep_cls=misclassified[misclassified['Actual']=='glm-5.3']['Predicted'].value_counts()
print(sep_cls)
glm_confusion = misclassified[(misclassified['Actual'] == 'glm-5.3') &(misclassified['Predicted'] == 'claude-fable-5')]
glm_confusion[['Text', 'Actual', 'Predicted']].head(3)
print(glm_confusion)
print(glm_confusion.iloc[0]['Text'])
glm_actual=errors[(errors['Actual']=='glm-5.3')&(errors['Predicted']=='glm-5.3')]
print('classified correctly as glm:',len(glm_actual))
print(glm_actual.iloc[0]['Text'])
print("Errors shape:", errors.shape)
print("\nActual GLM count:")
print((errors['Actual'] == 'glm-5.3').sum())
print("\nPredicted GLM count:")
print((errors['Predicted'] == 'glm-5.3').sum())
print("\nCorrect GLM count:")
print(((errors['Actual'] == 'glm-5.3') &  (errors['Predicted'] == 'glm-5.3')).sum())
# glm's turing test
turing_text = glm_confusion.iloc[0]['Text']
turing_char=char_tfidf.transform([turing_text])
print(turing_char.shape)
turing_word=word_tfidf.transform([turing_text])
print(turing_word.shape)
turing_combined = hstack([turing_char,turing_word])
print(turing_combined.shape)
# probabilty for llm
turing_prob=final_model.predict_proba(turing_combined)
print(turing_prob.shape)
# prob with exact name
prob_df=pd.DataFrame({'Model':final_model.classes_,'Probability':turing_prob[0]})
print(prob_df)
# prob for correct classification
correct_glm_text=glm_actual.iloc[0]['Text']
correct_glm_char = char_tfidf.transform([correct_glm_text])
correct_glm_word = word_tfidf.transform([correct_glm_text])
correct_glm_combined=hstack([correct_glm_char,correct_glm_word])
correct_glm_prob=final_model.predict_proba(correct_glm_combined)
print(correct_glm_prob.shape)
correct_glm_prob_df=pd.DataFrame({'Model':final_model.classes_,'Probability':correct_glm_prob[0]})
print(correct_glm_prob_df)
# investigation sol-luna
sol_luna=misclassified[(misclassified['Actual']=='gpt-5.6-sol' ) & (misclassified['Predicted']=='gpt-5.6-luna')]
print(sol_luna.shape)
# print(sol_luna.iloc[0]['Text'])
# print(sol_luna.iloc[1]['Text'])
# print(sol_luna.iloc[2]['Text'])
# print(sol_luna.iloc[3]['Text'])
# print(sol_luna.iloc[4]['Text'])
# print(sol_luna.iloc[5]['Text'])
# print(sol_luna.iloc[6]['Text'])
# print(sol_luna.iloc[7]['Text'])
# print(sol_luna.iloc[8]['Text'])
# print(sol_luna.iloc[9]['Text'])
# only sol
correct_sol = correct[correct['Actual'] == 'gpt-5.6-sol']
print(correct_sol.shape)
# print(correct_sol.iloc[0]['Text'])
# print(correct_sol.iloc[1]['Text'])
# print(correct_sol.iloc[2]['Text'])
# print(correct_sol.iloc[3]['Text'])
# print(correct_sol.iloc[4]['Text'])
# print(correct_sol.iloc[5]['Text'])
# print(correct_sol.iloc[6]['Text'])
# print(correct_sol.iloc[7]['Text'])
sol_error_text = sol_luna.iloc[0]['Text']
sol_correct_text = correct_sol.iloc[0]['Text']
print(sol_error_text)
print(sol_correct_text)
# numerical
sol_text=[sol_error_text,sol_correct_text]
sol_char=char_tfidf.transform(sol_text)
sol_word=word_tfidf.transform(sol_text)
sol_combined=hstack([sol_char,sol_word])
print(sol_combined)
sol_probabilities=final_model.predict_proba(sol_combined)
print(sol_probabilities.shape)
sol_prob_df=pd.DataFrame({'Model':final_model.classes_,'Misclassified_sol':sol_probabilities[0],'Correct_sol':sol_probabilities[1]})
print(sol_prob_df)
sol_error_texts=sol_luna['Text'].tolist()
sol_correct_texts=correct_sol['Text'].tolist()
print(len(sol_error_texts))
print(len(sol_correct_texts))
sol_error_char = char_tfidf.transform(sol_error_texts)
sol_error_word = word_tfidf.transform(sol_error_texts)
sol_correct_char = char_tfidf.transform(sol_correct_texts)
sol_correct_word = word_tfidf.transform(sol_correct_texts)
sol_error_combined = hstack([sol_error_char, sol_error_word])
sol_correct_combined = hstack([sol_correct_char, sol_correct_word])
print(sol_error_combined.shape)
print(sol_correct_combined.shape)
error_probs=final_model.predict_proba(sol_error_combined)
correct_probs=final_model.predict_proba(sol_correct_combined)
print(error_probs.shape)
print(correct_probs.shape)
error_avg=error_probs.mean(axis=0)
correct_avg=correct_probs.mean(axis=0)
print(error_avg)
print(correct_avg)
sol_comparison =pd.DataFrame({'Model':final_model.classes_,'Misclassified_sol':error_avg,'Correct_sol':correct_avg})
print(sol_comparison)
# classification report
classification_report_f1score=class_report.sort_values(by='f1-score',ascending=False)
print(classification_report_f1score)
# till now t=100% but v=32% which is train is done wisely but on coming to b=unseen data it is not perform well so 
# lets see what happens when we move from train to validation
generalisation_gap=(final_model_train_accuracy-final_model_accuracy)
print(generalisation_gap)
# now do hypertuning to reuduce overfitting
# C_values=[10,20,30,50,100]
# result=[]
# for c in C_values:
#       final_model = LogisticRegression(C=c, max_iter=1000)
#       final_model.fit(x_train_combined,y_train)
#       final_train_pred_h=final_model.predict(x_train_combined)
#       final_train_acc_h=accuracy_score(y_train,final_train_pred_h)
#       final_val_pred_h=final_model.predict(x_val_combined)
#       final_val_acc_h=accuracy_score(y_val,final_val_pred_h)
#       result.append({'C':c,'Training accuracy':final_train_acc_h,'Validation accuracy':final_val_acc_h})
# result_df=pd.DataFrame(result)
# print(result_df)
# for C_values=[0.001,0.1,1,10]
#    C  Training accuracy  Validation accuracy
# 0   0.001           0.748031             0.218519
# 1   0.100           0.825382             0.235185
# 2   1.000           0.994442             0.300000
# 3  10.000           1.000000             0.324074
# cvlaues=[10,20,50,100]
#  C  Training accuracy  Validation accuracy
# 0   10                1.0             0.324074
# 1   20                1.0             0.325926
# 2   30                1.0             0.320370
# 3   50                1.0             0.311111
# 4  100                1.0             0.311111
# now we do cross validation for c=10 aand c=10 becaue they give moreover same high val
# c_values=[10,20]
# cv_results={c:[] for c in c_values}
# for fold,(train_idx_cv,valid_idx_cv) in enumerate(
#       cv.split(text_train,y_train,groups=groups_train)
# ):
#       text_train_cv = text_train.iloc[train_idx_cv]
#       text_valid_cv = text_train.iloc[valid_idx_cv]
#       y_train_cv=y_train.iloc[train_idx_cv]
#       y_valid_cv=y_train.iloc[valid_idx_cv]
#       char_cv = TfidfVectorizer( analyzer='char', ngram_range=(3, 5),max_features=10000)
#       x_char_train_cv = char_cv.fit_transform(text_train_cv)
#       x_char_valid_cv = char_cv.transform(text_valid_cv)
#       word_cv = TfidfVectorizer(max_features=10000)
#       x_word_train_cv = word_cv.fit_transform(text_train_cv)
#       x_word_valid_cv = word_cv.transform(text_valid_cv)
#       x_train_cv = hstack([x_char_train_cv, x_word_train_cv])
#       x_valid_cv = hstack([x_char_valid_cv, x_word_valid_cv])
#       for c in c_values:
#             model = LogisticRegression(C=c, max_iter=1000)
#             model.fit(x_train_cv, y_train_cv)
#             pred = model.predict(x_valid_cv)
#             accuracy = accuracy_score(y_valid_cv, pred)
#             cv_results[c].append(accuracy)
# cv_avg={c:np.mean(scores) for c,scores in cv_results.items()}     
# for c,avg in cv_avg.items():
#       print(f'C={c}:Mean cv accuracy={avg:.4f}')
 
print(final_model.coef_.shape)
print(final_model.classes_[0])
weights = final_model.coef_[0]
top_indices = np.argsort(weights)[-10:][::-1]
print(top_indices)
# our all top indices are  word features because it is greater than 10000 so we need to ompletely make it as words
word_indices=top_indices-10000
top_words=word_tfidf.get_feature_names_out()[word_indices]
print(top_words)
top_weights=weights[top_indices]
feature_analysis=pd.DataFrame({'Features':top_words,'Weights':top_weights})
print(feature_analysis)
# low indieces which is negative coeff
low_indices=np.argsort(weights)[:10]
print(word_tfidf.get_feature_names_out()[low_indices-10000])
#mapping
char_features=char_tfidf.get_feature_names_out()
word_features=word_tfidf.get_feature_names_out()
for idx in low_indices:
    if idx<10000:
        feature=char_features[idx]
        feature_type='Character'
    else:
        feature=word_features[idx-10000]
        feature_type='Words'
print(idx,feature_type,repr(feature),weights[idx])

# for another class glm 5.3
print(final_model.classes_[9])
glm_weights=final_model.coef_[9]
print(glm_weights)
glm_top_indices=np.argsort(glm_weights)[-10:][::-1]
print(glm_top_indices)
glm_top_features = []
for idx in glm_top_indices:
    if idx < 10000:
        feature = char_tfidf.get_feature_names_out()[idx]
        feature_type = "Character"
    else:
        feature = word_tfidf.get_feature_names_out()[idx - 10000]
        feature_type = "Word"
    glm_top_features.append({
        'Feature': feature,
        'Type': feature_type,
        'Weight': glm_weights[idx]
    })
glm_top_df = pd.DataFrame(glm_top_features)
print(glm_top_df)
glm_bottom_indices = np.argsort(glm_weights)[:10]
glm_bottom_features = []
for idx in glm_bottom_indices:
    if idx < 10000:
        feature = char_tfidf.get_feature_names_out()[idx]
        feature_type = "Character"
    else:
        feature = word_tfidf.get_feature_names_out()[idx - 10000]
        feature_type = "Word"
    glm_bottom_features.append({
        'Feature': feature,
        'Type': feature_type,
        'Weight': glm_weights[idx]
    })
glm_bottom_df=pd.DataFrame(glm_bottom_features)
print(glm_bottom_df)
# how lr do final prediction 
# formula score=summation(tfif*weight)+intercept now we examine intercept
print(final_model.intercept_)
intercept_df=pd.DataFrame({'Model':final_model.classes_,'Intercept':final_model.intercept_})
print(intercept_df)
# the complestep is features -> Scores -> softmax -> prediction
# now we need to do two steps raw score and softmax 
# for raw score there will be decision function() and for softmax we use prediction_proba()
# raw score
raw_score_turing=final_model.decision_function(turing_combined)
print(raw_score_turing.shape)
print(raw_score_turing)
turing_comparison=pd.DataFrame({'Model':final_model.classes_,'Turing_rawScore':raw_score_turing[0],'Probability':turing_prob[0]})
print(turing_comparison.sort_values(by='Probability',ascending=False))
# how softmax works
exp_score=np.exp(raw_score_turing[0])
mannual=exp_score/np.sum(exp_score)
print(mannual)
comparison=np.allclose(mannual,turing_prob[0])
print(comparison)
# improving model and reducing overfitting
from sklearn.feature_selection import SelectKBest,chi2
selector=SelectKBest(score_func=chi2,k=5000)
x_train_selected=selector.fit_transform(x_train_combined,y_train)
print(x_train_selected.shape)
x_val_selected = selector.transform(x_val_combined)
print(x_val_selected.shape)
selected_model = LogisticRegression(C=10, max_iter=1000)
selected_model.fit(x_train_selected, y_train)
selected_model_pred=selected_model.predict(x_val_selected)
selected_model_accuracy=accuracy_score(y_val,selected_model_pred)
print("Selected model accuracy:", selected_model_accuracy)
selected_model_train_pred=selected_model.predict(x_train_selected)
selected_model_train_acc=accuracy_score(y_train,selected_model_train_pred)
print('Selected model  training accuracy :',selected_model_train_acc)
# folds
k_values=[5000,10000,15000,20000]
k_results={k:[] for k in k_values}
for fold,(train_idx_cv,valid_idx_cv) in enumerate(
    cv.split(text_train,y_train,groups=groups_train)
):
    text_train_cv = text_train.iloc[train_idx_cv]
    text_valid_cv = text_train.iloc[valid_idx_cv]
    y_train_cv = y_train.iloc[train_idx_cv]
    y_valid_cv = y_train.iloc[valid_idx_cv]
    char_cv = TfidfVectorizer( analyzer='char', ngram_range=(3, 5),max_features=10000)
    x_char_train_cv = char_cv.fit_transform(text_train_cv)
    x_char_valid_cv = char_cv.transform(text_valid_cv)
    word_cv = TfidfVectorizer(max_features=10000)
    x_word_train_cv = word_cv.fit_transform(text_train_cv)
    x_word_valid_cv = word_cv.transform(text_valid_cv)
    x_train_cv = hstack([x_char_train_cv, x_word_train_cv])
    x_valid_cv = hstack([x_char_valid_cv, x_word_valid_cv])
#     for k in k_values:
#      selector_cv = SelectKBest(score_func=chi2, k=k)
#      x_train_selected_cv = selector_cv.fit_transform (x_train_cv, y_train_cv)
#      x_valid_selected_cv = selector_cv.transform(x_valid_cv)
#      model_cv = LogisticRegression(C=10, max_iter=1000)
#      model_cv.fit(x_train_selected_cv, y_train_cv)
#      pred_cv = model_cv.predict(x_valid_selected_cv)
#      accuracy_cv = accuracy_score(y_valid_cv, pred_cv)
#      k_results[k].append(accuracy_cv)
#      print(f'k={k},Accuracy={accuracy_cv:.4f}')

# since it gives good validation on 20000 features because reducing features may remove important feature so we need to rely on 20000
# lets investigate training data of each class to examine why every class has diff percent
# # l1 reg
# l1_model=LogisticRegression(C=100,l1_ratio=1,solver='saga',max_iter=3000)
# l1_model.fit(x_train_cv,y_train_cv)
# l1_pred=l1_model.predict(x_valid_cv)
# l1_accu=accuracy_score(y_valid_cv,l1_pred)
# print('L1 accuracy for val:',l1_accu)
# l1_train_pred=l1_model.predict(x_train_cv)
# l1_train_accu=accuracy_score(y_train_cv,l1_train_pred)
# print('L1 accuracy for train:',l1_train_accu)
# zero_count=np.sum(l1_model.coef_==0)
# total_count=l1_model.coef_.size
# zero_count_percentage=zero_count/total_count
# print("Zero count:",zero_count)
# print("Total count:",total_count)
# print("Percentage:",zero_count_percentage)
# now word ngram changing
# scores=[]
# for fold,(train_idx_cv,valid_idx_cv) in enumerate(
#     cv.split(text_train,y_train,groups=groups_train)
# ):
#     text_train_cv=text_train.iloc[train_idx_cv]
#     text_valid_cv=text_train.iloc[valid_idx_cv]
#     y_train_cv = y_train.iloc[train_idx_cv]
#     y_valid_cv = y_train.iloc[valid_idx_cv]
#     char_cv = TfidfVectorizer( analyzer='char', ngram_range=(3, 5),max_features=10000)
#     x_char_train_cv = char_cv.fit_transform(text_train_cv)
#     x_char_valid_cv = char_cv.transform(text_valid_cv)
#     word_cv = TfidfVectorizer(max_features=10000)
#     x_word_train_cv = word_cv.fit_transform(text_train_cv)
#     x_word_valid_cv = word_cv.transform(text_valid_cv)
#     x_train_cv = hstack([x_char_train_cv, x_word_train_cv])
#     x_valid_cv = hstack([x_char_valid_cv, x_word_valid_cv])
#     model = LogisticRegression(C=10, max_iter=1000)
#     model.fit(x_train_cv, y_train_cv)
#     pred = model.predict(x_valid_cv)
#     accuracy = accuracy_score(y_valid_cv, pred)
#     scores.append(accuracy)
# print(scores)
# print("Mean CV Accuracy:", np.mean(scores))
    
# after submitting version 1 we got 0.319 soo lets moove
from sklearn.metrics import balanced_accuracy_score
scores={}
for char_range in [(3,5),(2,6)]:
    fold_scores=[]
    for train_idx_cv, valid_idx_cv in cv.split( text_train, y_train, groups=groups_train):
        text_train_cv = text_train.iloc[train_idx_cv]
        text_valid_cv = text_train.iloc[valid_idx_cv]
        y_train_cv = y_train.iloc[train_idx_cv]
        y_valid_cv = y_train.iloc[valid_idx_cv]
        char_tfidf = TfidfVectorizer(analyzer='char',ngram_range=char_range,max_features=10000)
        word_tfidf = TfidfVectorizer(max_features=10000)
        char_train = char_tfidf.fit_transform(text_train_cv)
        char_valid = char_tfidf.transform(text_valid_cv)
        word_train = word_tfidf.fit_transform(text_train_cv)
        word_valid = word_tfidf.transform(text_valid_cv)
        x_train_cv = hstack([char_train, word_train])
        x_valid_cv = hstack([char_valid, word_valid])
        model = LogisticRegression(C=10, max_iter=1000)
        model.fit(x_train_cv, y_train_cv)
        predictions = model.predict(x_valid_cv)
        score = balanced_accuracy_score(y_valid_cv, predictions)
        fold_scores.append(score)
        scores[char_range]=fold_scores
for char_range,fold_scores in scores.items():
    print(f'Char_range {char_range}:'
          f'Mean:{np.mean(fold_scores):.4f}')
