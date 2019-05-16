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
The `create_input_vector` method preprocesses the text data in another 