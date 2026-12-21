import os
import pandas as pd
import numpy as np
import joblib

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import io
import base64

from django.conf import settings
from django.shortcuts import render, redirect
from django.contrib.auth import authenticate
from django.contrib.auth import login as auth_login
from django.contrib.auth import logout as auth_logout
from django.contrib import messages



# HOME PAGE


def home(request):

    return render(request, 'home.html')




# ABOUT PAGE


def about(request):

    return render(request, 'about.html')



# LOGIN PAGE

def login(request):

    if request.method == 'POST':

        username = request.POST.get('username')

        password = request.POST.get('password')

        user = authenticate(
            request,
            username=username,
            password=password
        )

        if user is not None:

            auth_login(request, user)

            return redirect('prediction')

        else:

            messages.error(
                request,
                'Invalid username or password!'
            )

    return render(request, 'login.html')



# LOGOUT PAGE

def logout(request):

    auth_logout(request)

    return redirect('login')



# LOAD RAINFALL DATA


def load_rainfall_data():

    file_path = os.path.join(
        settings.BASE_DIR,
        'rainfall.csv'
    )

    df = pd.read_csv(file_path)

    return df



# LOAD TRAINED RAINFALL MODEL


def load_rainfall_model():

    model_path = os.path.join(
        settings.BASE_DIR,
        'model',
        'best_rainfall_model.pkl'
    )

    model = joblib.load(model_path)

    return model



# CREATE PYTHON CHART


def create_chart():

    buffer = io.BytesIO()

    plt.savefig(
        buffer,
        format='png',
        bbox_inches='tight'
    )

    buffer.seek(0)

    chart = base64.b64encode(
        buffer.getvalue()
    ).decode('utf-8')

    plt.close()

    buffer.close()

    return chart



# RAINFALL ANALYSIS


def analysis(request):

    df = load_rainfall_data()

    # Convert date

    df['Date'] = pd.to_datetime(
        df['Data Acquisition Time'],
        format='%d-%m-%Y %H:%M',
        errors='coerce'
    )

    # Convert rainfall

    df['Rainfall'] = pd.to_numeric(
        df['Manual Daily Rainfall (mm)'],
        errors='coerce'
    )

    # Remove missing values

    df = df.dropna(
        subset=['Date', 'Rainfall']
    )

    # Extract year and month

    df['Year'] = df['Date'].dt.year

    df['Month'] = df['Date'].dt.month


    # MONTHLY RAINFALL


    monthly_data = df.groupby(
        'Month'
    )['Rainfall'].sum()

    month_names = [
        'Jan', 'Feb', 'Mar', 'Apr',
        'May', 'Jun', 'Jul', 'Aug',
      'Sep', 'Oct', 'Nov', 'Dec'
    ]

    monthly_labels = [
        month_names[i - 1]
        for i in monthly_data.index
    ]

    monthly_values = monthly_data.tolist()

    plt.figure(figsize=(10, 5))

    plt.bar(
        monthly_labels,
        monthly_values
    )

    plt.title('Monthly Rainfall Analysis')

    plt.xlabel('Month')

    plt.ylabel('Rainfall (mm)')

    plt.tight_layout()

    monthly_chart = create_chart()


    # YEARLY RAINFALL


    yearly_data = df.groupby(
        'Year'
    )['Rainfall'].sum()

    yearly_labels = yearly_data.index.astype(
        str
    ).tolist()

    yearly_values = yearly_data.tolist()

    plt.figure(figsize=(10, 5))

    plt.plot(
        yearly_labels,
        yearly_values,
        marker='o'
    )

    plt.title('Yearly Rainfall Trend')

    plt.xlabel('Year')

    plt.ylabel('Rainfall (mm)')

    plt.xticks(rotation=45)

    plt.tight_layout()

    yearly_chart = create_chart()


   # SEASONAL RAINFALL


    def get_season(month):

        if month in [6, 7, 8, 9]:

            return 'Southwest Monsoon'

        elif month in [10, 11, 12]:

            return 'Northeast Monsoon'

        elif month in [3, 4, 5]:

            return 'Summer'

        else:

            return 'Winter'

    df['Season'] = df['Month'].apply(
        get_season
    )

    seasonal_data = df.groupby(
        'Season'
    )['Rainfall'].sum()

    seasonal_labels = seasonal_data.index.tolist()

    seasonal_values = seasonal_data.tolist()

    plt.figure(figsize=(8, 6))

    plt.pie(
        seasonal_values,
        labels=seasonal_labels,
        autopct='%1.1f%%'
    )

    plt.title('Seasonal Rainfall Distribution')

    seasonal_chart = create_chart()


    # RAINFALL INTENSITY


    def classify_rainfall(value):

        if value <= 2.4:

            return 'No Significant Rain'

        elif value <= 15.5:

            return 'Light Rain'

        elif value <= 64.4:

            return 'Moderate Rain'

        elif value <= 115.5:

            return 'Heavy Rain'

        elif value <= 204.4:

            return 'Very Heavy Rain'

        else:

            return 'Extremely Heavy Rain'

    df['Intensity'] = df['Rainfall'].apply(
        classify_rainfall
    )

    intensity_data = df['Intensity'].value_counts()

    intensity_labels = intensity_data.index.tolist()

    intensity_values = intensity_data.tolist()

    plt.figure(figsize=(10, 5))

    plt.bar(
        intensity_labels,
        intensity_values
    )

    plt.title('Rainfall Intensity Classification')

    plt.xlabel('Rainfall Category')

    plt.ylabel('Number of Records')

    plt.xticks(rotation=30, ha='right')

    plt.tight_layout()

    intensity_chart = create_chart()


    # SEND DATA TO HTML


    context = {

        'monthly_chart': monthly_chart,

        'yearly_chart': yearly_chart,

        'seasonal_chart': seasonal_chart,

        'intensity_chart': intensity_chart,

        'total_rainfall': round(
            df['Rainfall'].sum(), 2
        ),

        'average_rainfall': round(
            df['Rainfall'].mean(), 2
        ),

        'maximum_rainfall': round(
            df['Rainfall'].max(), 2
        ),

        'total_records': len(df)

    }

    return render(
        request,
        'analysis.html',
        context
    )



# DISTRICT COMPARISON


def comparison(request):

    df = load_rainfall_data()

    # Clean district names

    df['District'] = (
        df['District'].astype(str).str.strip().str.title()
    )

    # Convert rainfall

    df['Rainfall'] = pd.to_numeric(
        df['Manual Daily Rainfall (mm)'],
        errors='coerce'
    )

    df = df.dropna(
        subset=['District', 'Rainfall']
    )

    # Calculate district rainfall

    district_data = df.groupby('District').agg(

        Total_Rainfall=('Rainfall', 'sum'),

        Average_Rainfall=('Rainfall', 'mean'),

        Maximum_Rainfall=('Rainfall', 'max'),

        Total_Records=('Rainfall', 'count'),

        Total_Stations=('Station', 'nunique')

    ).reset_index()

    # Sort districts

    district_data = district_data.sort_values(
        by='Total_Rainfall',
        ascending=False
    )

    # Round values

    district_data['Total_Rainfall'] = (
        district_data['Total_Rainfall'].round(2)
    )

    district_data['Average_Rainfall'] = (
        district_data['Average_Rainfall'].round(2)
    )

    district_data['Maximum_Rainfall'] = (
        district_data['Maximum_Rainfall'].round(2)
    )

    # Highest and lowest rainfall districts

    highest_district = ''

    highest_rainfall = 0

    lowest_district = ''

    lowest_rainfall = 0

    if not district_data.empty:

        highest_district = district_data.iloc[0]['District']

        highest_rainfall = district_data.iloc[0]['Total_Rainfall']

        lowest_district = district_data.iloc[-1]['District']

        lowest_rainfall = district_data.iloc[-1]['Total_Rainfall']

    context = {

        'district_data': district_data.to_dict('records'),

        'district_labels': district_data['District'].tolist(),

        'total_rainfall': district_data['Total_Rainfall'].tolist(),

        'average_rainfall': district_data['Average_Rainfall'].tolist(),

        'maximum_rainfall': district_data['Maximum_Rainfall'].tolist(),

        'highest_district': highest_district,

        'highest_rainfall': highest_rainfall,

        'lowest_district': lowest_district,

        'lowest_rainfall': lowest_rainfall,

        'total_districts': len(district_data)

    }

    return render(
        request,
        'comparison.html',
        context
    )



# STATION ANALYSIS


def station(request):

    # Load rainfall dataset

    df = load_rainfall_data()

    # Clean station names

    df['Station'] = df['Station'].astype(str).str.strip()

    # Convert rainfall column into numbers

    df['Rainfall'] = pd.to_numeric(
        df['Manual Daily Rainfall (mm)'],
        errors='coerce'
    )

    # Convert date column

    df['Date'] = pd.to_datetime(
        df['Data Acquisition Time'],
        format='%d-%m-%Y %H:%M',
        errors='coerce'
    )

    # Remove missing values

    df = df.dropna(
        subset=['Station', 'Rainfall', 'Date']
    )

    # Get all station names

    stations = sorted(df['Station'].unique().tolist())

    # Get selected station from HTML form

    selected_station = request.GET.get('station', '').strip()

    # Default values

    total_rainfall = 0

    average_rainfall = 0

    maximum_rainfall = 0

    total_records = 0

    station_data = []

    # Check whether a station is selected

    if selected_station:

        # Filter selected station records

        filtered_data = df[
            df['Station'] == selected_station
        ].copy()

        # Calculate rainfall statistics

        if not filtered_data.empty:

            total_rainfall = round(
                filtered_data['Rainfall'].sum(), 2
            )

            average_rainfall = round(
                filtered_data['Rainfall'].mean(), 2
            )

            maximum_rainfall = round(
                filtered_data['Rainfall'].max(), 2
            )

            total_records = len(filtered_data)

            # Sort records by date

            filtered_data = filtered_data.sort_values(
                by='Date',
                ascending=False
            )

            # Prepare rainfall history

            history = filtered_data[
                ['Date', 'Rainfall']
            ].copy()

            # Format date

            history['Date'] = history['Date'].dt.strftime(
                '%d-%m-%Y'
            )

            # Convert into dictionary

            station_data = history.to_dict(
                orient='records'
            )

    # Send data to HTML page

    context = {

        'stations': stations,

        'selected_station': selected_station,

        'total_rainfall': total_rainfall,

        'average_rainfall': average_rainfall,

        'maximum_rainfall': maximum_rainfall,

        'total_records': total_records,

        'station_data': station_data,

    }

    return render(
        request,
        'station.html',
        context
    )



# RAINFALL PREDICTION


def prediction(request):

    # Check user login

    if not request.user.is_authenticated:

        messages.warning(
            request,
            'Please login first to access Rainfall Prediction.'
        )

        return redirect('login')

    # Load rainfall dataset

    df = load_rainfall_data()

    # Convert date

    df['Date'] = pd.to_datetime(
        df['Data Acquisition Time'],
        format='%d-%m-%Y %H:%M',
        errors='coerce'
    )

    # Convert rainfall

    df['Rainfall'] = pd.to_numeric(
        df['Manual Daily Rainfall (mm)'],
        errors='coerce'
    )

    # Clean station and district names

    df['Station'] = df['Station'].astype(str).str.strip()

    df['District'] = df['District'].astype(str).str.strip()

    # Remove missing values

    df = df.dropna(
        subset=['Date', 'Rainfall', 'Station', 'District']
    )

    # Get station names

    stations = sorted(
        df['Station'].unique().tolist()
    )

    # Default values

    predicted_rainfall = None

    intensity = None

    error = None

    selected_station = ''

    selected_date = ''

    district = ''


    # PREDICTION PROCESS


    if request.method == 'POST':

        selected_station = request.POST.get(
            'station', ''
        ).strip()

        selected_date = request.POST.get(
            'date', ''
        )

        try:

            # Check input values

            if not selected_station or not selected_date:

                raise ValueError(
                    'Please select station and date.'
                )

            # Convert selected date

            prediction_date = pd.to_datetime(
                selected_date
            )

            # Get previous station records

            station_data = df[
                (df['Station'] == selected_station) &
                (df['Date'] < prediction_date)
            ].sort_values(
                by='Date'
            )

            # Check previous records

            if len(station_data) < 7:

                raise ValueError(
                    'Not enough previous rainfall records for prediction.'
                )

            # Get previous rainfall values

            rainfall_values = station_data[
                'Rainfall'
            ].tolist()

            # Previous 3 rainfall values

            previous_3_days = rainfall_values[-3:]

            # Previous 7 rainfall values

            previous_7_days = rainfall_values[-7:]

            # GET DISTRICT


            selected_district = station_data.iloc[-1]['District']

            district = selected_district


            # PREPARE MODEL INPUT


            input_data = pd.DataFrame([{

                'District': selected_district,

                'Station': selected_station,

                'Previous3DayAverage': np.mean(
                    previous_3_days
                ),

                'Previous7DayAverage': np.mean(
                    previous_7_days
                ),

                'Previous3DayStd': np.std(
                    previous_3_days,
                    ddof=1
                ),

                'Previous7DayStd': np.std(
                    previous_7_days,
                    ddof=1
                ),

                'PreviousDayRainfall': rainfall_values[-1],

                'Month': prediction_date.month,

                'DayOfYear': prediction_date.dayofyear

            }])


            # LOAD TRAINED MODEL


            model = load_rainfall_model()


            # PREDICT RAINFALL


            predicted_rainfall = float(
                model.predict(input_data)[0]
            )

            predicted_rainfall = round(
                max(0, predicted_rainfall),
                2
            )


            # RAINFALL INTENSITY

            if predicted_rainfall <= 2.4:

                intensity = 'No Significant Rain'

            elif predicted_rainfall <= 15.5:

                intensity = 'Light Rain'

            elif predicted_rainfall <= 64.4:

                intensity = 'Moderate Rain'

            elif predicted_rainfall <= 115.5:

                intensity = 'Heavy Rain'

            elif predicted_rainfall <= 204.4:

                intensity = 'Very Heavy Rain'

            else:

                intensity = 'Extremely Heavy Rain'

        except Exception as e:

            error = str(e)


    # SEND DATA TO HTML


    context = {

        'district': district,

        'stations': stations,

        'selected_station': selected_station,

        'selected_date': selected_date,

        'predicted_rainfall': predicted_rainfall,

        'intensity': intensity,

        'error': error

    }

    return render(
        request,
        'prediction.html',
        context
    )



# FLOOD RISK ASSESSMENT


def floodrisk(request):

    df = load_rainfall_data()

    # Convert rainfall

    df['Rainfall'] = pd.to_numeric(
        df['Manual Daily Rainfall (mm)'],
        errors='coerce'
    )

    # Clean district names

    df['District'] = (
        df['District'].astype(str).str.strip().str.title()
    )

    # Remove missing values

    df = df.dropna(
        subset=['District', 'Rainfall']
    )

    # Calculate district rainfall

    district_data = df.groupby('District').agg(

        Total_Rainfall=('Rainfall', 'sum'),

        Average_Rainfall=('Rainfall', 'mean'),

        Maximum_Rainfall=('Rainfall', 'max'),

        Total_Records=('Rainfall', 'count')

    ).reset_index()


    # CALCULATE FLOOD RISK


    def calculate_risk(rainfall):

        if rainfall > 115.5:

            return 'Very High'

        elif rainfall > 64.4:

            return 'High'

        elif rainfall > 15.5:

            return 'Moderate'

        else:

            return 'Low'

    district_data['Risk_Level'] = (
        district_data['Maximum_Rainfall'].apply(
            calculate_risk
        )
    )

    # Round values

    district_data['Total_Rainfall'] = (
        district_data['Total_Rainfall'].round(2)
    )

    district_data['Average_Rainfall'] = (
        district_data['Average_Rainfall'].round(2)
    )

    district_data['Maximum_Rainfall'] = (
        district_data['Maximum_Rainfall'].round(2)
    )

    # Sort districts

    district_data = district_data.sort_values(
        by='Maximum_Rainfall',
        ascending=False
    )

    # Count risk levels

    risk_counts = district_data['Risk_Level'].value_counts()


    # SEND DATA TO HTML


    context = {

        'risk_records': district_data.to_dict('records'),

        'total_districts': len(district_data),

        'very_high_count': risk_counts.get('Very High', 0),

        'high_count': risk_counts.get('High', 0),

        'moderate_count': risk_counts.get('Moderate', 0),

        'low_count': risk_counts.get('Low', 0)

    }

    return render(
        request,
        'floodrisk.html',
        context
    )



# OTHER WORKS PAGE


def works(request):

    return render(request, 'works.html')