#!/usr/bin/env python
# coding: utf-8

# # NLP NETURAL LAUGAUGE PROCESSING (TEXT-EMOTIONAL)

# In[3]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# In[4]:


df = pd.read_csv('train.txt',sep = ';',header = None,names = ['text','emotion'])


# In[5]:


df.head()


# In[6]:


df.isnull().sum()


# In[7]:


unique_emotions = df['emotion'].unique()
unique_emotions


# In[8]:


emotion_numbers = {}
i = 0
for emo in unique_emotions:
  emotion_numbers[emo] = i
  i +=1

df['emotion'] = df['emotion'].map(emotion_numbers)
df


# In[9]:


df['text'] = df['text'].apply(lambda x : x.lower())


# In[10]:


import string

def remove_punc(txt):
  return txt.translate(str.maketrans('','',string.punctuation))


# In[11]:


df['text'] = df['text'].apply(remove_punc)


# In[12]:


def remove_numbers(txt):
    new = ""
    for i in txt:
        if not i.isdigit():
            new = new + i
    return new

df['text'] = df['text'].apply(remove_numbers)


# In[13]:


def remove_emojis(txt):
    new = ""
    for i in txt:
        if i.isascii():
            new += i
    return new

df['text'] = df['text'].apply(remove_emojis)


# In[14]:


import nltk


# In[15]:


from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


# In[16]:


nltk.download('punkt')
nltk.download('stopwords')


# In[17]:


stop_words = set(stopwords.words('english'))
stop_words


# In[18]:


df.loc[1]['text']


# In[19]:


def remove(txt):
  words = txt.split()
  cleaned = []
  for i in words:
    if not i in stop_words:
      cleaned.append(i)

  return ' '.join(cleaned)


# In[20]:


df['text'] = df['text'].apply(remove)


# In[21]:


df.loc[1]['text']


# In[22]:


df.head()


# In[23]:


from sklearn.model_selection import train_test_split


# In[24]:


X_train, X_test, y_train, y_test = train_test_split(df['text'], df['emotion'], test_size=0.20, random_state=42)


# In[25]:


from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

bow_vectorizer = CountVectorizer()
X_train_bow = bow_vectorizer.fit_transform(X_train)
X_test_bow = bow_vectorizer.transform(X_test)


nb_model = MultinomialNB()
nb_model.fit(X_train_bow, y_train)


pred_bow = nb_model.predict(X_test_bow)
print(accuracy_score(y_test, pred_bow))


# In[26]:


pred_bow


# In[27]:


tfidf_vectorizer = TfidfVectorizer()
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)


nb2_model = MultinomialNB()
nb2_model.fit(X_train_tfidf,y_train)


# In[28]:


y_pred = nb2_model.predict(X_test_tfidf)


# In[29]:


print(accuracy_score(y_test, y_pred))


# In[30]:


from sklearn.linear_model import LogisticRegression


# In[31]:


logistic_model = LogisticRegression(max_iter=1000)


# In[32]:


logistic_model.fit(X_train_tfidf,y_train)


# In[33]:


log_pred = logistic_model.predict(X_test_tfidf)


# In[35]:


print(accuracy_score(y_test,log_pred ))


# In[ ]:




