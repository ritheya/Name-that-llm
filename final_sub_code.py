import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
path='/kaggle/input/competitions/name-that-llm'
train=pd.read_csv(f'{path}/train.csv')
test=pd.read_csv(f'{path}/test.csv')
x_train=train['text']
y_train=train['model']
x_test=test['text']
char_tfidf=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=10000)
x_char_train=char_tfidf.fit_transform(x_train)
x_char_test=char_tfidf.transform(x_test)
word_tfidf=TfidfVectorizer(max_features=10000)
x_word_train=word_tfidf.fit_transform(x_train)
x_word_test=word_tfidf.transform(x_test)
x_train_combined=hstack([x_char_train,x_word_train])
x_test_combined=hstack([x_char_test,x_word_test])
final_model=LogisticRegression(C=10,max_iter=1000)
final_model.fit(x_train_combined,y_train)
predictions=final_model.predict(x_test_combined)
submission=pd.DataFrame({'id':test['id'],'model':predictions})
submission.to_parquet('/kaggle/working/submission.parquet',index=False)