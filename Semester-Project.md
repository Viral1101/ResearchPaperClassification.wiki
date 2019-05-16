# Semester Project

## Objective
Construct a web-based application that can accept a PDF of a journal article and identify topics from the text.

## Motivation
Writing research papers is a time consuming process. The most important part, the background research, takes quite a while to complete on its own. Complicating the matter is that many papers initially identified as relevant, may turn out to be not as relevant after reading the paper. Having extra information on articles could save a researcher time and effort.

## Background
The National Library of Medicine (NLM) has an extensive collection of scientific literature at its disposal. To facilitate the searchability of this database, the material is hand-evaluated for context and indices are assigned to the work. These indices fall under the term Medical Subject Headings (MeSH), and allow for quick searching of journal articles by subject through the National Center for Biotechnology Information ([NCBI](https://www.ncbi.nlm.nih.gov/))

## Architecture
The application runs as a Django server with calls to Firebase. Latent Dirichlet allocation and LSTM predictions are handled by backend Python code. The original LDA implementation in this project was written by Josh Reeves, the remainder of the project was complete by Dave Walsh.

## Django
The primary interactive portions of the Django code are contained in [urls.py](https://github.com/Viral1101/ResearchPaperClassification/blob/master/src/pub_class/urls.py) and [views.py](https://github.com/Viral1101/ResearchPaperClassification/blob/master/src/pub_class/views.py). Navigation is sent to urls.py which calls definitions set in views.py to process information and pass that data on to the appropriate webpage for visualization.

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

## 