# Semester Project

## Introduction
Machine learning contains many different methods for processing information and identifying patterns. Natural language processing is an extension of these capabilities onto human language. This makes it possible to identify trends in sentiment among twitter posts and other social media for business and research applications. Similarly, Latent Dirichlet allocation can identify trends within a document that center around a particular set of topics. These methods should be capable of facilitating the automatic identification of topics in scientific literature.

## Motivation
Writing research papers is a time consuming process. The most important part, the background research, takes quite a while to complete on its own. Complicating the matter is that many papers initially identified as relevant, may turn out to be not as relevant after reading the paper. Having extra information on articles could save a researcher time and effort.

## Background
The National Library of Medicine (NLM) has an extensive collection of scientific literature at its disposal. To facilitate the searchability of this database, the material is hand-evaluated for context and indices are assigned to the work. These indices fall under the term Medical Subject Headings (MeSH), and allow for quick searching of journal articles by subject through the National Center for Biotechnology Information ([NCBI](https://www.ncbi.nlm.nih.gov/)). This process is in the process of being automated.

## Proposed solution
A web-based citation manager would provide a user interface to the application of topic identification. The application will be build upon a database to save this information for quick retrieval later.

## Architecture
The application runs as a Django server with calls to Firebase. Latent Dirichlet allocation and LSTM predictions are handled by backend Python code. The 

###  Django
The primary interactive portions of the Django code are contained in [urls.py](https://github.com/Viral1101/ResearchPaperClassification/blob/master/src/pub_class/urls.py) and [views.py](https://github.com/Viral1101/ResearchPaperClassification/blob/master/src/pub_class/views.py). Navigation is sent to urls.py which calls definitions set in views.py to process information and pass that data on to the appropriate webpage for visualization. More information will be given to cover the upload and predicts sections since they contain the processing for LDA analysis and LSTM prediction.

```python
urlpatterns = [
    url(r'^admin/', admin.site.urls),
    url(r'^$', views.login),
    url(r'^postsign/', views.postsign),
    url(r'^logout/', views.logout, name="logout"),
    url(r'^register/', views.register, name="register"),
    url(r'^postsignup/', views.postsignup, name="postsignup"),
    url(r'^index/', views.index, name="index"),
    url(r'^create/', views.create, name='create'),
    url(r'^post_create/', views.post_create, name='post_create'),
    url(r'^check/', views.check, name='check'),
    url(r'^post_check/', views.post_check, name='post_check'),
    url(r'^upload/', views.upload, name='upload'),
    url(r'^publications/', views.publications, name='publications'),
    url(r'^phrases/(?P<pid>\d+)/$', views.phrases, name='phrases'),
    url(r'^update', views.update, name='update'),
    url(r'^abstracts', views.abstract, name='abstracts'),
    url(r'^predicts/(?P<pid>\d+)/$', views.predicts, name='predicts')
    ]
```

### Upload
Clicking on Upload in the left hand bar brings up a page prompting the user to upload a PDF. After uploading the document, the user clicks on submit which triggers an Ajax call to start the LDA topic modeling.

```jquery
$.ajaxSetup({
     beforeSend: function(xhr, settings) {
         if (!csrfSafeMethod(settings.type) && !this.crossDomain) {
             xhr.setRequestHeader("X-CSRFToken", csrf_value);
        }
    }
});
$.ajax({
    url: '/post_create/',
    type: "POST",
    dataType: "json",
    data: JSON.stringify({url: downloadURL}),
    success: function(msg){
        alert(msg);
    }
});
```

The web call to /post_create/ triggers a call to `def post_create(request)` in the views python file. This sets up the initial JSON for uploading to Firebase and sends the URL of the uploaded PDF off to the LDA topic modeler.

```python
    phrase_list = getJSON(url) # Initial call to get the topics from the LDA topic modeler
    phrase_list = json.loads(phrase_list)
    print(phrase_list)

    data = {
        "title": title,
        "url": url,
        "authors": authors['authors'],
        "phrases": phrase_list
    }

    database.child('users').child(a).child('pubs').child(millis).set(data)
    # database.child('users').child(a).child('pubs').child(millis).update(authors)
    name = database.child('users').child(a).child('details').child('name').get().val()
```

### getJSON
The `getJSON` method retrieves the topic information from the LDA topic modeler and packs it into a JSON to prepare for uploading to Fireabse.

```python
# download the file with a specified filename
urllib.request.urlretrieve(url, filename)

# store the topics created by LDA topic modeling
sentences = Model.create_input_vector(filename)

count = len(sentences)
phrases = []
for i in range(0, count):
    temp = {
        "phrase": sentences[i]
        }
        phrases.append(temp)

#convert to json
output = json.dumps(phrases)
```

### create_input_vector
The `create_input_vector` method receives the preprocessed text after PDF processing. The text is then used to create the LDA topic model using the bag of words (bow) method courtesy of the gensim library.

```python
def create_input_vector(filename):
    filenames = [filename]

    preprocessed_files = list()
    for file in filenames:
        preprocessed_files.append(Processing.preprocess_file(file))

    # Find most used n-grams in the file
    top_ngram_list = find_top_ngrams(preprocessed_files[0], 100)

    # Separate topics by LDA
    dictionary = gensim.corpora.Dictionary(preprocessed_files)
    bow_corpus = [dictionary.doc2bow(file) for file in preprocessed_files]

    topic_amount = 5
    topic_list = list()

    lda_model = gensim.models.LdaMulticore(bow_corpus, num_topics=topic_amount, id2word=dictionary, passes=100, workers=2)

    # Save Topics generated by LDA
    for i in range(0, topic_amount):
        word_list = list()
        words = lda_model.show_topic(i, 10)
        for word in words:
            word_list.append(word[0])
        topic_list.append(word_list)

    # return unique topics
    return list(dict.fromkeys(np.array(topic_list).flat))
```

![](https://github.com/Viral1101/ResearchPaperClassification/blob/master/Documentation/topics.PNG)

### Abstracts
A large collection of abstracts and their Medical Subject Headings were obtained from the National Library of Medicine located at [https://www.nlm.nih.gov/databases/download/mesh.html](https://www.nlm.nih.gov/databases/download/mesh.html). The files were downloaded as XML and processed with a utility function ([parse_xml.py](https://github.com/Viral1101/ResearchPaperClassification/blob/master/src/pub_class/parse_xml.py)) to build a training set and a test set for use with the web UI. The training set included the first five xml files available, and the test set used the 55th one.

To improve the model, only certain subject headings were included. These were identified by selecting the most frequently occurring 11 (due to a counting error) headings: `'Epitopes', 'Immunity, Cellular', 'Staining and Labeling', 'Antibody Formation', 'Genes', 'Hydrogen-Ion Concentration', 'Histocompatibility Antigens', 'Electroencephalography', 'Antigens', 'HLA Antigens', 'Aging'`.


```python
data2 = df[df['mesh'].isin(['Epitopes', 'Immunity, Cellular', 'Staining and Labeling', 'Antibody Formation', 'Genes',
                               'Hydrogen-Ion Concentration', 'Histocompatibility Antigens', 'Electroencephalography',
                               'Antigens', 'HLA Antigens', 'Aging'])]
```

In the Abstracts page, the user is presented with a list of 86 abstracts extracted from the test dataset and their primary assigned MeSH. The clipboard on the right sends the abstract to the prediction algorithm to return a predicted MeSH.

![](https://github.com/Viral1101/ResearchPaperClassification/blob/master/Documentation/abstracts.PNG)
![](https://github.com/Viral1101/ResearchPaperClassification/blob/master/Documentation/predict.PNG) 

### LSTM
An LSTM was trained to expand the capabilities of the project. First the abstracts are tokenized and padded so the vectors are the same size.

```python
max_features = 5000
tokenizer = Tokenizer(num_words=max_features, split=' ')
tokenizer.fit_on_texts(data['abstract'].values)
X = tokenizer.texts_to_sequences(data['abstract'].values)
X = pad_sequences(X)

labelencoder = LabelEncoder()
integer_encoded = labelencoder.fit_transform(data['mesh'])
y = to_categorical(integer_encoded)
X_train, X_test, Y_train, Y_test = train_test_split(X,y, test_size = 0.33, random_state = 42)
print(X_train.shape,Y_train.shape)
print(X_test.shape,Y_test.shape)
```

The model is comprised of an embedding, spatial dropout, LSTM, and fully connected output layers.

```python
embed_dim = 128
lstm_out = 512
out_shape = Y_train.shape[1]

def createmodel():
    model = Sequential()
    model.add(Embedding(max_features, embed_dim,input_length = X.shape[1]))
    model.add(SpatialDropout1D(0.4))
    model.add(LSTM(lstm_out, dropout=0.2, recurrent_dropout=0.2))
    model.add(Dense(out_shape, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model
```

The epochs and batch_sizes were played with using Google colab since it offers a more powerful environment before running the model on a local machine to more easily save the model. More than 10 epochs started showing evidence of overfitting since the loss value became erratic and unstable.

```python
epochs = 10
batch_size = 30

model = createmodel()
model.fit(X_train, Y_train, epochs=epochs, batch_size=batch_size, verbose = 1)
score,acc = model.evaluate(X_test,Y_test,verbose=2,batch_size=batch_size)

model.save('lstm_model.h5')
```

### Predict
When clicking the clipboard from the Abstracts page, the index of the abstract is sent to the `def predicts(request)` function. The model is loaded from the h5 file and the test data is loaded into a dataframe before being processed similarly as in preparing the LSTM model.

```python
    model = load_model('E:\\Documents\\GitHub\\ResearchPaperClassification\\src\\pub_class\\lstm_model.h5')
    text = data2.iloc[pid]['abstract']

    text = [text]
```

Using the saved model, the classes are predicted from the vectorized abstract. The predicted class is converted back into a string representation and passed on the the web page for display.

```python
    data['abstract'] = data['abstract'].apply(lambda x: x.lower())
    data['mesh'] = data['mesh'].apply(lambda x: x.lower())
    labelencoder = LabelEncoder()
    integer_encoded = labelencoder.fit_transform(data['mesh'])

    result = model.predict_classes(X)

    output = labelencoder.inverse_transform(result)[0]
```

## Results
The LSTM model showed really good accuracy while training (95%), but the validation accuracy was not nearly as good (53%). This is likely because of the size of the abstracts and the divergent nature of the vocabulary contained within them. It is fairly common in biological research to use gene names, which are generally indicated by capitalized letters but can also be referred to by their proper name. Additionally, there are a vast number of different genes that could be discussed.  

![](https://github.com/Viral1101/ResearchPaperClassification/blob/master/Documentation/result.PNG)

## Challenges
Originally, the MeSHs were not limited. The caused the models originally attempted to contain over 5000 possible classes. As a result, they took an excessive amount of time to train in order to evaluate before they required alteration. There was a desire to switch over to GPU processing, however, there doesn't appear to be much support for AMD GPUs at present on a Windows device. The availability of Google colab saved the model training portion.

## Future work
The prediction is not very good at all for the abstracts. There may be a way to adjust the LSTM to give better output; it might even prove interesting to run the LDA topics through a neural net for classification against the Medical Subject Headings. A CNN could be explored as well. Additionally, parsing out the citation information from the PDF would be useful for a purported citation manager. The HTML portion is not, at present, dogmatically Django; the HTML needs be cleaned up to abstract the website sections (header, nav-bars, etc.) away from the content.