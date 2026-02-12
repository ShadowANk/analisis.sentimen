
import pandas as pd
from google_play_scraper import Sort, reviews
from sklearn import svm
import numpy as np
from PIL import Image
from wordcloud import WordCloud, STOPWORDS, ImageColorGenerator
import matplotlib.pyplot as plt
from collections import Counter
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from nltk.stem import PorterStemmer
from nltk.stem.snowball import SnowballStemmer
import seaborn as sns
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
import nltk
nltk.download('stopwords') 
from nltk.corpus import stopwords

"""**2.DATA COLECTION**"""

from google_play_scraper import Sort, reviews_all

app_id = 'app.bpjs.mobile'
def get_reviews(app_id, lang='id', count=5000, sort=Sort.NEWEST, filter_score_with=None, filter_device_with=None, continuation_token=None):
  try:
    result, continuation_token = reviews(
        app_id,
        lang=lang,
        country='id',
        sort=sort,
        count=count,
        filter_score_with=filter_score_with,
        filter_device_with=filter_device_with,
        continuation_token=continuation_token
    )
    return result,continuation_token
  except Exception as e:
    print("Error:", e)
    return None, None

reviews_data, continuation_token = get_reviews(app_id)

if reviews_data is not None:
  print("Jumlah Ulasan:", len (reviews_data))
  if len(reviews_data) > 0:
    print("Contoh ulasan:")
    print(reviews_data[0])

  else:
    print("Tidak dapat mengambil ulasan")

import csv

def export_to_csv(reviews, file_name='hasil_ulasan_app_bpjs.csv'):
  if reviews:
    fieldnames = ['Review ID', 'Username', 'Rating', 'Review Text', 'Date']

    with open(file_name, mode='w', newline='', encoding='utf-8') as csvfile:
      writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
      writer.writeheader()
      for review in reviews:
        writer.writerow({
            'Review ID': review.get('reviewId'),
            'Username': review.get('userName'),
            'Rating': review.get('score'),
            'Review Text': review.get('content'),
            'Date': review.get('at').strftime('%Y-%m-%d %H:%M:%S') if review.get('at') else None
        })
    print(f"Data ulasan berhasil diekspor ke {file_name}")
  else:
    print("Tidak ada ulasan untuk diekspor.")

export_to_csv(reviews_data)

"""**3.PREPROCESSING**

3.1 cleaning data duplikat
"""

import pandas as pd

df = pd.read_csv('hasil_ulasan_app_bpjs.csv')

df.info()

df.drop_duplicates(subset = "Review Text", keep = 'first', inplace= True)

df.info()

df.head(25)

"""3.2 cleaning (noise)"""

def remove_URL(tweet):
  if tweet is not None and isinstance(tweet, str):
    url = re.compile(r'https?://\S+|www\.\S+')
    return url.sub(r'', tweet)
  else:
    return tweet

def remove_html(tweet):
  if tweet is not None and isinstance(tweet, str):
    html = re.compile(r'<.*?>|&([a-z0-9]+|#[0-9]{1,6}|#x[0-9a-f]{1,6});')
    return re.sub(html, '', tweet)
  else:
    return tweet

def remove_emoji(tweet):
  if tweet is not None and isinstance(tweet, str):
    emoji_pattern = re.compile("["
        u"\U0001F600-\U0001F64F"  # emoticons
        u"\U0001F300-\U0001f5FF"  # symbols & pictographs
        u"\U0001F680-\U0001f6FF"  # transport & map symbols
        u"\U0001F700-\U0001f77F"  # alchemical symbols
        u"\U0001F780-\U0001f7FF"  # Geometric Shape Extended
        u"\U0001F800-\U0001f8FF"  # Supplemental Arrows-C
        u"\U0001F900-\U0001f9FF"  # Supplemental Symbols and Pictographs
        u"\U0001FA70-\U0001fAFF"  # Symbols and Pictographs Extended-A
        u"\U0001F004-\U0001f0CF"  # Additional emoticons
        u"\U0001F1E0-\U0001f1FF"  # Flags
                           "]", flags=re.UNICODE)
    return emoji_pattern.sub(r'', tweet)
  else:
    return tweet

def remove_symbols_and_numbers(tweet):
  if tweet is not None and isinstance(tweet, str):
    tweet = re.sub(r'[^\w\s]', '', tweet)
    tweet = re.sub(r'\d+', '', tweet)
  return tweet

df['cleaning'] = df['Review Text'].apply(lambda x: remove_URL(x))
df['cleaning'] = df['cleaning'].apply(lambda x: remove_html(x))
df['cleaning'] = df['cleaning'].apply(lambda x: remove_emoji(x))
df['cleaning'] = df['cleaning'].apply(lambda x: remove_symbols_and_numbers(x))

df.head(25)

"""3.3 stopword (menghapus kata" yang tidak memiliki makna)"""

from nltk.corpus import stopwords
nltk.download('stopwords')
stop_words = stopwords.words('indonesian')

def remove_stopwords(text_tokens):

  if isinstance(text_tokens, str):
    text_tokens = text_tokens.split()
  return [word for word in text_tokens if word not in stop_words]
df['tokenize'] = df['cleaning'].apply(lambda x: x.split() if isinstance(x, str) else [])

df['stopword removal'] = df['tokenize'].apply(lambda x: remove_stopwords(x))

df.head(25)

"""3.4 teks preprocessing (steaming) (merubah kata menjadi kata dasar)"""

factory = StemmerFactory()
Stemmer = factory.create_stemmer()

def stem_text(word_list):
  if isinstance(word_list, list):
    return [Stemmer.stem(word) for word in word_list]
  return []

df['stemming'] = df['stopword removal'].apply(lambda x: ' '.join(stem_text(x)))

df.head(25)

"""**4.LABELING LEXICON**

4.1 preparation lexicon (library word)
"""

positive_lexicon = [
    'bagus', 'baik', 'suka', 'puas', 'mantap', 'mudah', 'membantu', 'cepat',
    'solusi', 'berfungsi', 'nyaman', 'memuaskan', 'oke', 'sangat baik', 'hebat'
]
negative_lexicon = [
    'buruk', 'jelek', 'susah', 'kecewa', 'sulit', 'error', 'masalah', 'lambat',
    'rusak', 'tidak berfungsi', 'parah', 'payah', 'gagal', 'kurang', 'lelet', 'aneh', 'repot','sampah'
]

netral_lexicon = [

]

"""4.2 menghitung skor sentimen"""

def get_sentiment_score(text):
  score = 0
  if isinstance(text, str):
    words = text.split()
    for word in words:
      if word in positive_lexicon:
        score += 1
      elif word in negative_lexicon:
        score -= 1
  return score
df['sentiment_score'] = df['stemming'].apply(get_sentiment_score)

"""4.3 menentukan label sentimen"""

def get_sentiment_label(score):
  if score > 0:
    return 'positive'
  elif score < 0:
    return 'negative'
  else:
    return 'neutral'

df['sentiment_label'] = df['sentiment_score'].apply(get_sentiment_label)

print(df[['Review Text', 'stemming', 'sentiment_score', 'sentiment_label']].head(10))
print('\nSentiment Distribution:')
print(df['sentiment_label'].value_counts())

"""4.4 Menghitung frekuensi kata positif dan negatif"""

def determine_sentiment(text):
    positive_count = sum(1 for word in text.split() if word in positive_lexicon)
    negative_count = sum(1 for word in text.split() if word in negative_lexicon)
    if positive_count > negative_count:
        return 'positive'
    elif negative_count > positive_count:
        return 'negative'
    else:
        return 'neutral'

"""4.5 handling missing value"""

def replace_none_sentiment(sentiments):
  replace_flag = "Positif"

  for i in range(len(sentiments)):
    if sentiments.iloc[i] is None:
      sentiments.iloc[i] = replace_flag
  return sentiments

"""4.6 automatic data labeling"""

df['sentiment_label'] = df['stemming'].apply(determine_sentiment)
df['sentiment_label'] = replace_none_sentiment(df['sentiment_label'])


df.to_csv('hasil_sentimen_ulasan_app_bpjs.csv', index=False)
print("'berhasil'")

"""4.7 data spliting (train & test)"""

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(df['stemming'], df['sentiment_label'], test_size=0.2, random_state=42)

train_set = pd.DataFrame({'text': X_train, 'sentiment': y_train})
train_set.to_csv('train_data.csv', index=False)

test_set = pd.DataFrame({'text': X_test, 'sentiment': y_test})
test_set.to_csv('test_data.csv', index=False)

print(f'Jumlah Data Latih: {len(X_train)}')
print(f'Jumlah Data Uji: {len(X_test)}')

"""4.8 visualisasi data spliting"""

train_size = len(X_train)
test_size = len(X_test)
plt.figure(figsize=(8, 6))
bars = plt.bar(['Data Latih', ' Data Uji'], [train_size, test_size], color=['blue','orange'])

for bar in bars:
  height = bar.get_height()
  plt.text(bar.get_x() + bar.get_width()/2, height, f'{height}', ha='center', va='bottom')

plt.title('Jumlah Data Latih dan Data Uji')
plt.xlabel('Jenis Data')
plt.ylabel('Jumlah Data')
plt.show()

"""**5.MODELING**

5.1 penerapan svm
"""

vectorizer = TfidfVectorizer()

vectorizer = CountVectorizer()
X_train_vectorized = vectorizer.fit_transform(X_train.fillna(''))
X_test_vectorized = vectorizer.transform(X_test.fillna(''))

print("Matriks Vektorisasi Data Latih:")
print(X_train_vectorized.toarray())

print("\nSebagian kecil Matriks Vektorisasi untuk Data Latih:")
print(X_train_vectorized[:5,:].toarray())

# Mendapatkan nama fitur (kata-kata) dari vectorizer
feature_names = vectorizer.get_feature_names_out()

# Membuat DataFrame dari sebagian kecil matriks vektorisasi data latih
df_vectorized_sample = pd.DataFrame(X_train_vectorized[:5,:].toarray(), columns=feature_names)

print("Matriks Vektorisasi Data Latih (5 Baris Pertama):")
print(df_vectorized_sample)

print(f"\nBentuk (Shape) Matriks Vektorisasi Data Latih: {X_train_vectorized.shape}")
print(f"\nBentuk (Shape) Matriks Vektorisasi Data Uji: {X_test_vectorized.shape}")
svm = SVC(kernel='linear')
svm.fit(X_train_vectorized, y_train)

import pickle

pickle.dump(svm, open("model_lexicon.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer_lexicon.pkl", "wb"))


y_pred_svm = svm.predict(X_test_vectorized)

"""**6.EVALUASI MODEL**"""

cm_svm = confusion_matrix(y_test, y_pred_svm)
print("SVM Confusion Matrix:")
print(cm_svm)

def plot_confusion_matrix(model_name, y_true, y_pred):
  cm = confusion_matrix(y_true, y_pred)

  plt.figure(figsize=(8, 6))
  sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
              xticklabels=['Positif', 'Negatif', 'Netral'],
              yticklabels=['Positif', 'Negatif', 'Netral'])
  plt.title(f"{model_name} Confusion Matrix")
  plt.xlabel("Predicted Label")
  plt.ylabel("True Label")
  plt.show()

plot_confusion_matrix("SVM", y_test, y_pred_svm)

accuracy_svm = accuracy_score(y_test, y_pred_svm)
print(f"Akurasi SVM: {accuracy_svm}")
print("")

accuracy_svm_percentage = accuracy_svm * 100
print("SVM Accuracy:", "{:2f}%".format(accuracy_svm_percentage))
print("")

print("SVM Classification Report:")
print(classification_report(y_test, y_pred_svm))

"""optional EDA

wordcloud
"""

df['Review Text'] = df['Review Text'].fillna('')

text = ''.join(df['Review Text'].astype(str).tolist())

stopword = set(STOPWORDS)
stopword.update(['https', 'co', 'RT', '...', 'amp'])

wc = WordCloud(stopwords=stopword, background_color='black', width=1600, height=800)
wc.generate(text)

plt.figure(figsize=(10,5))
plt.imshow(wc, interpolation='bilinear')
plt.axis('off')
plt.show()

text = ''.join(df['Review Text'])
tokens = text.split()
word_counts = Counter(tokens)
top_word = word_counts.most_common(10)
word, count = zip(*top_word)
colors = plt.cm.tab10(range(len(word)))
plt.figure(figsize=(12, 6))
bars = plt.bar(word, count, color=colors)
plt.title('Frekuensi Kata', fontsize=12, fontweight='bold')
plt.xlabel("Kata-kata sering muncul", fontsize=12, fontweight='bold')
plt.ylabel("Jumlah Kata", fontsize=12, fontweight='bold')
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(fontsize=10)

for bar, num in zip(bars, count):
  plt.text(bar.get_x() + bar.get_width() / 2, num + 1, str(num), fontsize=12, color='black', ha='center')

plt.show()

"""visualisasi hasil analisis sentimen"""

sentiment_counts = df['sentiment_label'].value_counts()
sns.set_style('whitegrid')

fig, ax = plt.subplots(figsize=(10, 6))
ax = sns.barplot(x=sentiment_counts.index, y=sentiment_counts.values, palette='viridis', hue=sentiment_counts.index, legend=False)
plt.title('Hasil Analisis Sentimen', fontsize=12, pad=20)
plt.xlabel('Class Sentimen', fontsize=12, labelpad=10)
plt.ylabel('Jumlah', fontsize=12, labelpad=10)

total = len(df['sentiment_label'])

for i, count in enumerate(sentiment_counts.values):
  Percentage = f'{100 * count / total:.2f}%'
  ax.text(i, count + 0.10, f'{count}\n({Percentage})', ha='center', va='bottom')

plt.show()

"""visualisasi rating"""

data = pd.read_csv("hasil_sentimen_ulasan_app_bpjs.csv")
data.info()
rating_counts = data['Rating'].value_counts()
rating_counts = rating_counts.sort_index()

plt.figure(figsize=(8, 6))
plt.bar(rating_counts.index, rating_counts.values, color='skyblue')
plt.xlabel('Rating')
bars = plt.bar(rating_counts.index, rating_counts.values, color='skyblue')
plt.title('Jumlah Rating', fontsize=14, fontweight='bold')
plt.ylabel('Jumlah', fontsize=12, fontweight='bold')
plt.xlabel('Rating', fontsize=12, fontweight='bold')
plt.ylabel('Jumlah', fontsize=12, fontweight='bold')
plt.xticks(rating_counts.index)

for bar in bars:
  height = bar.get_height()
  plt.text(bar.get_x() + bar.get_width()/2, height, f'{height}', ha='center', va='bottom')

plt.show()

data.info()

"""PERBANDINGAN RATING BASED

baca data
"""

data = pd.read_csv("hasil_ulasan_app_bpjs.csv")
print("Daftar Kolom:", data.columns)

"""penerapan rating based"""

def labeling_rating(rating):
    if rating >= 4:
        return 'positive'
    elif rating == 3:
        return 'neutral'
    else:
        return 'negative'

df['rating_label'] = df['Rating'].apply(labeling_rating)

df.to_csv("hasil_sentimen_ulasan_app_bpjs.csv", index=False)

print("\n===== MODEL 2: SVM DENGAN LABEL RATING =====")

X_rating = df['stemming']
y_rating = df['rating_label']

X_train_rat, X_test_rat, y_train_rat, y_test_rat = train_test_split(
    X_rating, y_rating, test_size=0.2, random_state=42
)

vectorizer_rat = CountVectorizer()

X_train_vec_rat = vectorizer_rat.fit_transform(X_train_rat.fillna(''))
X_test_vec_rat = vectorizer_rat.transform(X_test_rat.fillna(''))

model_rat = SVC(kernel='linear')
model_rat.fit(X_train_vec_rat, y_train_rat)

import pickle

pickle.dump(model_rat, open("model_rating.pkl", "wb"))
pickle.dump(vectorizer_rat, open("vectorizer_rating.pkl", "wb"))


y_pred_rat = model_rat.predict(X_test_vec_rat)

accuracy_rat = accuracy_score(y_test_rat, y_pred_rat)

print("Akurasi SVM (Rating Based):", accuracy_rat * 100, "%")
print(classification_report(y_test_rat, y_pred_rat))