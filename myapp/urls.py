
from django.urls import path
from . import views

urlpatterns = [

    path('', views.home, name='home'),

    path('home/', views.home, name='home'),

    path('about/', views.about, name='about'),

    path('login/', views.login, name='login'),

    path('logout/', views.logout, name='logout'),

    path('analysis/', views.analysis, name='analysis'),

    path('comparison/', views.comparison, name='comparison'),

    path('station/', views.station, name='station'),

    path('prediction/', views.prediction, name='prediction'),

    path('floodrisk/', views.floodrisk, name='floodrisk'),
    path('works/', views.works, name='works'),

  

]
