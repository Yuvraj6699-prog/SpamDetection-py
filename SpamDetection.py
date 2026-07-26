import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import streamlit as st

data = pd.read_csv('D:\\Code Playground\\Spam email detection\\spam.csv')
data.columns = data.columns.str.strip().str.lower()

data.drop_duplicates(inplace=True)
data['category'] = data['category'].replace(['ham','spam'],['not','spam'])
print(data.head())

mess = data['message']
cat = data['category']

(mess_train, mess_test, cat_train, cat_test) = train_test_split(mess, cat, test_size = 0.2)

cv = CountVectorizer(stop_words='english')
features = cv.fit_transform(mess_train)

#creating model

model = MultinomialNB()
model.fit(features, cat_train)

#test out model

features_test = cv.transform(mess_test)
#print(model.score(features_test, cat_test))
#predict Data
def predict(message):
    input_message = cv.transform([message]).toarray()
    result = model.predict(input_message)
    return result

st.header('Spam Detection')

input_mess = st.text_input('Enter Message Here')
if st.button('Validate'):
    if input_mess.strip():
        output = predict(input_mess)
        prediction = str(output[0])
        st.write(f'Prediction: {prediction}')
    else:
        st.warning('Please enter a message first.')

