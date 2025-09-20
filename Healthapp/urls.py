from django.urls import path
from . import views

urlpatterns = [
 path('', views.home, name='home'),
 path('eda/', views.eda_view, name='eda'),
 path('predict/', views.predict, name='predict'),
 ]