#!/usr/bin/env python
# coding: utf-8

# # BAG OF WORDS
IT IS A APPORACH TO CONVERT WORDS IN 0 AND 1 (NEWMERIC FORM) IN ML
# In[38]:


from sklearn.feature_extraction.text import CountVectorizer


# In[39]:


document=[
    "I love pizza",
    "pizza is the best",
    "I love pasta",
    "pasta is grate"
]


# In[40]:


vectorizer=CountVectorizer()


# In[41]:


x=vectorizer.fit_transform(document)


# In[42]:


print("Vocabulary", vectorizer.get_feature_names_out())
print("\nBOW Matrix:\n", x.toarray())


# # TF (TERM-FREQURENCY)- IDF (INVERSE DATA FREQURENCY) 

# In[43]:


from sklearn.feature_extraction.text import TfidfVectorizer


# In[44]:


document=[
    "I love pizza",
    "pizza is the best",
    "I love pasta",
    "pasta is grate"
]


# In[45]:


vectorizer=TfidfVectorizer()


# In[46]:


x=vectorizer.fit_transform(document)


# In[47]:


print("Vocabulary", vectorizer.get_feature_names_out())
print("\nBOW Matrix:\n", x.toarray())


# In[ ]:





# In[ ]:




