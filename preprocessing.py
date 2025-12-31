import re
from sklearn.feature_extraction.text import TfidfVectorizer

def clean_text(text):
    text=text.lower()
    text=re.sub(r'[^a-z\s]',' ',text)
    return text.strip()

def vectorization(messages,vectorizer=None,fit=True):
    """Convert text to tf features"""
    if vectorizer is None:
        vectorizer=TfidfVectorizer(max_features=1000)
    if fit:
            X=vectorizer.fit_transform(messages)
    else:
            X=vectorizer.transform(messages)
    return X,vectorizer
    
ltext='ugedghjhdesjd'
a=clean_text(ltext)
print(a)