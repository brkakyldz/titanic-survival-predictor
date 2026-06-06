import streamlit as st
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] button {
        font-size: 18px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Load model and preprocessing pipeline
@st.cache_resource
def load_pipeline():
    pipeline = joblib.load('xgb_model.pkl')
    return pipeline

# Load data for visualizations
@st.cache_data
def load_data():
    df = pd.read_csv('./dataset/titanic.csv')
    # Data cleaning
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df.drop('Cabin', axis=1, inplace=True)
    df.dropna(inplace=True)
    return df

# Sidebar navigation
st.sidebar.title("🚢 Titanic Survival Predictor")
page = st.sidebar.radio("Select Page", ["🎯 Prediction", "📊 Analysis & Graphs"])

if page == "🎯 Prediction":
    st.title("🎯 Titanic Survival Predictor")
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Passenger Information")
        
        # Passenger Class
        pclass = st.selectbox(
            "Passenger Class",
            options=[1, 2, 3],
            help="1 = First Class, 2 = Second Class, 3 = Third Class"
        )
        
        # Sex
        sex = st.selectbox(
            "Sex",
            options=["male", "female"]
        )
        
        # Age
        age = st.slider(
            "Age (years)",
            min_value=0,
            max_value=100,
            value=30,
            step=1
        )
    
    with col2:
        st.subheader("Travel Details")
        
        # Number of Siblings/Spouses
        sibsp = st.selectbox(
            "Number of Siblings/Spouses Aboard",
            options=range(0, 9),
            help="SibSp: Number of siblings/spouses aboard the Titanic"
        )
        
        # Number of Parents/Children
        parch = st.selectbox(
            "Number of Parents/Children Aboard",
            options=range(0, 7),
            help="Parch: Number of parents/children aboard the Titanic"
        )
        
        # Fare
        fare = st.number_input(
            "Ticket Fare (£)",
            min_value=0.0,
            max_value=600.0,
            value=50.0,
            step=1.0
        )
    
    # Embarked Port
    embarked = st.selectbox(
        "Port of Embarkation",
        options=["C", "Q", "S"],
        help="C = Cherbourg, Q = Queenstown, S = Southampton"
    )
    
    st.markdown("---")
    
    # Make prediction
    if st.button("🔮 Predict Survival", use_container_width=True):
        try:
            # Load pipeline (preprocessor + model)
            pipeline = load_pipeline()
            
            # Create input dataframe with same structure as training
            input_data = pd.DataFrame({
                'Pclass': [pclass],
                'Sex': [sex],
                'Age': [age],
                'SibSp': [sibsp],
                'Parch': [parch],
                'Fare': [fare],
                'Embarked': [embarked]
            })
            
            # Make prediction using the pipeline
            prediction = pipeline.predict(input_data)[0]
            prediction_proba = pipeline.predict_proba(input_data)[0]
            
            # Display results
            st.markdown("---")
            st.subheader("📋 Prediction Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if prediction == 1:
                    st.success("✅ Likely to Survive")
                else:
                    st.error("❌ Unlikely to Survive")
            
            with col2:
                st.metric("Survival Probability", f"{prediction_proba[1]*100:.2f}%")
            
            with col3:
                st.metric("Non-Survival Probability", f"{prediction_proba[0]*100:.2f}%")
            
            # Display passenger summary
            st.markdown("---")
            st.subheader("👤 Passenger Summary")
            summary_df = pd.DataFrame({
                'Feature': ['Class', 'Sex', 'Age', 'Siblings/Spouses', 'Parents/Children', 'Fare', 'Embarked Port'],
                'Value': [f"Class {pclass}", sex.capitalize(), f"{age} years", sibsp, parch, f"£{fare:.2f}", embarked]
            })
            st.table(summary_df)
            
        except Exception as e:
            st.error(f"❌ Error in prediction: {str(e)}")
            st.info("Please ensure all inputs are valid and the pipeline is properly saved.")

elif page == "📊 Analysis & Graphs":
    st.title("📊 Titanic Dataset Analysis & Visualizations")
    st.markdown("---")
    
    # Load data
    df = load_data()
    
    st.markdown(f"**Dataset Shape:** {df.shape[0]} passengers, {df.shape[1]} features")
    
    # Create tabs for different visualizations
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🎓 Survival by Class", 
        "👥 Survival by Sex", 
        "📈 Survival by Age",
        "💰 Survival by Fare",
        "📊 Correlation Heatmap"
    ])
    
    with tab1:
        st.subheader("Survival Rate by Passenger Class")
        
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.countplot(data=df, x='Pclass', hue='Survived', ax=ax, palette='Set2')
        ax.set_xlabel('Passenger Class', fontsize=12, fontweight='bold')
        ax.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax.set_title('Survival Distribution by Passenger Class', fontsize=14, fontweight='bold')
        ax.set_xticklabels(['1st Class', '2nd Class', '3rd Class'])
        st.pyplot(fig)
        
        # Statistics
        survival_by_class = df.groupby('Pclass')['Survived'].agg(['sum', 'count', 'mean'])
        survival_by_class.columns = ['Survived', 'Total', 'Survival Rate']
        survival_by_class['Survival Rate'] = (survival_by_class['Survival Rate'] * 100).round(2)
        st.dataframe(survival_by_class, use_container_width=True)
    
    with tab2:
        st.subheader("Survival Rate by Sex")
        
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.countplot(data=df, x='Sex', hue='Survived', ax=ax, palette='husl')
        ax.set_xlabel('Sex', fontsize=12, fontweight='bold')
        ax.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax.set_title('Survival Distribution by Sex', fontsize=14, fontweight='bold')
        st.pyplot(fig)
        
        # Statistics
        survival_by_sex = df.groupby('Sex')['Survived'].agg(['sum', 'count', 'mean'])
        survival_by_sex.columns = ['Survived', 'Total', 'Survival Rate']
        survival_by_sex['Survival Rate'] = (survival_by_sex['Survival Rate'] * 100).round(2)
        st.dataframe(survival_by_sex, use_container_width=True)
    
    with tab3:
        st.subheader("Survival Distribution by Age")
        
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.histplot(data=df, x='Age', hue='Survived', ax=ax, kde=True, bins=30, palette='Set1')
        ax.set_xlabel('Age (years)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Count', fontsize=12, fontweight='bold')
        ax.set_title('Age Distribution by Survival Status', fontsize=14, fontweight='bold')
        st.pyplot(fig)
        
        # Statistics
        col1, col2 = st.columns(2)
        with col1:
            avg_age_survived = df[df['Survived'] == 1]['Age'].mean()
            st.metric("Average Age (Survived)", f"{avg_age_survived:.2f} years")
        with col2:
            avg_age_not_survived = df[df['Survived'] == 0]['Age'].mean()
            st.metric("Average Age (Did Not Survive)", f"{avg_age_not_survived:.2f} years")
    
    with tab4:
        st.subheader("Survival by Fare Price")
        
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.boxplot(data=df, x='Survived', y='Fare', ax=ax, palette='pastel')
        ax.set_xlabel('Survived', fontsize=12, fontweight='bold')
        ax.set_ylabel('Fare (£)', fontsize=12, fontweight='bold')
        ax.set_title('Ticket Fare Distribution by Survival Status', fontsize=14, fontweight='bold')
        ax.set_xticklabels(['Did Not Survive', 'Survived'])
        st.pyplot(fig)
        
        # Statistics
        col1, col2 = st.columns(2)
        with col1:
            avg_fare_survived = df[df['Survived'] == 1]['Fare'].mean()
            st.metric("Average Fare (Survived)", f"£{avg_fare_survived:.2f}")
        with col2:
            avg_fare_not_survived = df[df['Survived'] == 0]['Fare'].mean()
            st.metric("Average Fare (Did Not Survive)", f"£{avg_fare_not_survived:.2f}")
    
    with tab5:
        st.subheader("Correlation Heatmap")
        
        # Calculate correlations
        numeric_df = df[['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'Survived']].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(numeric_df, annot=True, fmt='.2f', cmap='coolwarm', ax=ax, 
                    center=0, square=True, linewidths=1)
        ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
        st.pyplot(fig)
    
    st.markdown("---")
    st.subheader("📈 Key Insights")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        overall_survival = (df['Survived'].sum() / len(df) * 100)
        st.metric("Overall Survival Rate", f"{overall_survival:.1f}%")
    
    with col2:
        female_survival = (df[df['Sex'] == 'female']['Survived'].sum() / len(df[df['Sex'] == 'female']) * 100)
        st.metric("Female Survival Rate", f"{female_survival:.1f}%")
    
    with col3:
        male_survival = (df[df['Sex'] == 'male']['Survived'].sum() / len(df[df['Sex'] == 'male']) * 100)
        st.metric("Male Survival Rate", f"{male_survival:.1f}%")
    
    with col4:
        avg_age = df['Age'].mean()
        st.metric("Average Passenger Age", f"{avg_age:.1f} years")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p style='color: #888; font-size: 12px;'>
        🚢 Titanic Survival Prediction Model | Built with Streamlit & XGBoost
    </p>
</div>
""", unsafe_allow_html=True)
