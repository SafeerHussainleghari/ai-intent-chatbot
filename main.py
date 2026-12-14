import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
texts=['hello','hi there','good morning','bye','see you','goodbye','what courses','course list','study programs','contact office','email address','phone number']
labels=['greeting']*3+['bye']*3+['courses']*3+['contact']*3
model=make_pipeline(TfidfVectorizer(),MultinomialNB()).fit(texts,labels)
responses={'greeting':'Hello! How can I help?','bye':'Goodbye!','courses':'Check the official course catalog.','contact':'Check the official contact page.'}
while True:
    msg=input('You: ')
    if msg.lower()=='exit': break
    if not set(re.findall(r'\w+',msg.lower())) & set(model[0].vocabulary_):
        print('Bot: I do not understand.'); continue
    print('Bot:',responses[model.predict([msg])[0]])
