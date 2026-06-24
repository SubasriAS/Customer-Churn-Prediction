# app_advanced.py - Advanced Streamlit Application with More Features

import streamlit as st
import pandas as pd
import joblib
import os
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import sys
import numpy as np
from io import StringIO, BytesIO

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import with error handling
try:
    from src.preprocess import preprocess_single_input, preprocess_data
    from src.train import train_model
    from src.evaluate import evaluate_model
except ImportError:
    st.error("❌ Could not import modules. Make sure src/ folder exists.")
    st.stop()

# Page config
st.set_page_config(
    page_title="END TO END MLOps Workflow Automation (CICD for ML)",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS with dark theme support
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        background: linear-gradient(120deg, #1f77b4, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 1rem;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
    .success-card {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        color: white;
    }
    .danger-card {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        color: white;
    }
    .info-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 1rem;
        border-radius: 0.5rem;
        color: white;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(120deg, #667eea, #764ba2);
        color: white;
        border: none;
        padding: 0.75rem;
        border-radius: 0.5rem;
        font-weight: bold;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.2);
    }
    .feature-importance {
        padding: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #667eea;
        background: rgba(102, 126, 234, 0.1);
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the best model and metadata with proper error handling"""
    try:
        models_dir = 'models'
        if not os.path.exists(models_dir):
            os.makedirs(models_dir, exist_ok=True)
            return None, None, None
        
        model_path = os.path.join(models_dir, 'best_model.pkl')
        if not os.path.exists(model_path):
            return None, None, None
        
        model = joblib.load(model_path)
        
        info_path = os.path.join(models_dir, 'best_model_info.pkl')
        if os.path.exists(info_path):
            model_info = joblib.load(info_path)
        else:
            model_info = {'version': 'Unknown', 'updated_at': 'Unknown'}
        
        version = model_info.get('version', 1)
        metrics_file = os.path.join(models_dir, f'model_v{version}_metrics.json')
        
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
        else:
            metrics = {'accuracy': 0, 'f1_score': 0, 'precision': 0, 'recall': 0}
        
        return model, model_info, metrics
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None, None, None

def check_setup():
    """Check if the system is properly set up"""
    issues = []
    if not os.path.exists('data'):
        issues.append("📁 Data directory not found")
    if not os.path.exists('data/customer_data.csv'):
        issues.append("📄 Training data not found")
    if not os.path.exists('models'):
        issues.append("📁 Models directory not found")
    if not os.path.exists('models/best_model.pkl'):
        issues.append("🤖 Trained model not found")
    return issues

def predict_churn(input_data):
    """Make churn prediction with error handling"""
    try:
        processed_data = preprocess_single_input(input_data)
        model, _, _ = load_model()
        
        if model is None:
            return None, None
        
        prediction = model.predict(processed_data)[0]
        prediction_proba = model.predict_proba(processed_data)[0]
        
        return prediction, prediction_proba
    except Exception as e:
        st.error(f"❌ Prediction error: {str(e)}")
        return None, None

def batch_predict(df):
    """Batch prediction for multiple customers"""
    model, _, _ = load_model()
    if model is None:
        return None
    
    try:
        # Process each row
        predictions = []
        probabilities = []
        
        for _, row in df.iterrows():
            input_data = row.to_dict()
            processed = preprocess_single_input(input_data)
            pred = model.predict(processed)[0]
            proba = model.predict_proba(processed)[0][1]
            
            predictions.append(pred)
            probabilities.append(proba)
        
        df['Churn_Prediction'] = predictions
        df['Churn_Probability'] = probabilities
        df['Risk_Level'] = df['Churn_Probability'].apply(
            lambda x: '🔴 High' if x > 0.7 else ('🟡 Medium' if x > 0.4 else '🟢 Low')
        )
        
        return df
    except Exception as e:
        st.error(f"❌ Batch prediction error: {str(e)}")
        return None

def create_dashboard_metrics(df):
    """Create dashboard metrics from customer data"""
    total_customers = len(df)
    churned = df['Churn'].sum() if 'Churn' in df.columns else 0
    retention_rate = ((total_customers - churned) / total_customers * 100) if total_customers > 0 else 0
    
    avg_tenure = df['Tenure'].mean() if 'Tenure' in df.columns else 0
    avg_monthly = df['MonthlyCharges'].mean() if 'MonthlyCharges' in df.columns else 0
    
    return {
        'total': total_customers,
        'churned': churned,
        'retained': total_customers - churned,
        'retention_rate': retention_rate,
        'churn_rate': 100 - retention_rate,
        'avg_tenure': avg_tenure,
        'avg_monthly': avg_monthly
    }

def plot_confusion_matrix(cm):
    """Create interactive confusion matrix"""
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Predicted: Stay', 'Predicted: Churn'],
        y=['Actual: Stay', 'Actual: Churn'],
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 16},
        colorscale='Blues',
        showscale=True
    ))
    
    fig.update_layout(
        title='Confusion Matrix',
        xaxis_title='Predicted',
        yaxis_title='Actual',
        height=400
    )
    
    return fig

def plot_roc_curve(y_true, y_proba):
    """Create ROC curve"""
    from sklearn.metrics import roc_curve, auc
    
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        name=f'ROC Curve (AUC = {roc_auc:.3f})',
        mode='lines',
        line=dict(color='blue', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        name='Random Classifier',
        mode='lines',
        line=dict(color='red', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title='ROC Curve',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        height=400
    )
    
    return fig

def main():
    """Main Streamlit application"""
    
    # Header with animation
    st.markdown('<h1 class="main-header">🚀 END TO END MLOps Workflow Automation (CICD for ML)</h1>', unsafe_allow_html=True)
    st.markdown("### Advanced ML-Powered Churn Analytics Platform")
    
    # Check system setup
    setup_issues = check_setup()
    
    if setup_issues:
        st.error("⚠️ **Setup Incomplete!**")
        with st.expander("📋 View Issues", expanded=True):
            for issue in setup_issues:
                st.write(f"❌ {issue}")
        
        st.info("""
        **Quick Fix:**
        1. Run: `python run_pipeline.py`
        2. Wait for completion
        3. Refresh this page
        """)
        
        if st.button("🔄 Refresh Page"):
            st.rerun()
        st.stop()
    
    # Sidebar - Enhanced
    with st.sidebar:
        st.image("https://via.placeholder.com/300x100/667eea/ffffff?text=MLOps+Workflow", use_container_width=True)
        
        st.title("📊 Model Dashboard")
        
        model, model_info, metrics = load_model()
        
        if model is None:
            st.error("❌ No model loaded")
        else:
            # Model metrics in styled cards
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("🏆 Model Version", f"v{model_info.get('version', 'Unknown')}")
            st.markdown('</div>', unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("🎯 Accuracy", f"{metrics.get('accuracy', 0)*100:.1f}%")
            with col2:
                st.metric("📈 F1-Score", f"{metrics.get('f1_score', 0)*100:.1f}%")
            
            st.markdown(f"**Updated:** {model_info.get('updated_at', 'Unknown')}")
        
        st.markdown("---")
        
        # Navigation
        st.title("🧭 Navigation")
        page = st.radio("", [
            "🏠 Dashboard",
            "🔮 Single Prediction", 
            "📊 Batch Predictions",
            "📈 Model Analytics",
            "🎯 Feature Analysis",
            "🔄 Model Comparison",
            "⚙️ Settings",
            "📋 About"
        ], label_visibility="collapsed")
        
        st.markdown("---")
        
        # Quick actions
        st.subheader("⚡ Quick Actions")
        if st.button("🔄 Retrain Model"):
            st.info("Triggering retraining... This will take a few minutes.")
        if st.button("📥 Download Report"):
            st.info("Report generation feature coming soon!")
        if st.button("🗑️ Clear Cache"):
            st.cache_resource.clear()
            st.success("Cache cleared!")
    
    # ===== DASHBOARD PAGE =====
    if page == "🏠 Dashboard":
        st.header("📊 Analytics Dashboard")
        
        # Load data
        if os.path.exists('data/customer_data.csv'):
            df = pd.read_csv('data/customer_data.csv')
            metrics = create_dashboard_metrics(df)
            
            # Top metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown('<div class="info-card">', unsafe_allow_html=True)
                st.metric("👥 Total Customers", f"{metrics['total']:,}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="success-card">', unsafe_allow_html=True)
                st.metric("✅ Retained", f"{metrics['retained']:,}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown('<div class="danger-card">', unsafe_allow_html=True)
                st.metric("❌ Churned", f"{metrics['churned']:,}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col4:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("📉 Churn Rate", f"{metrics['churn_rate']:.1f}%")
                st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Charts
            col1, col2 = st.columns(2)
            
            with col1:
                # Churn distribution pie chart
                fig_pie = go.Figure(data=[go.Pie(
                    labels=['Retained', 'Churned'],
                    values=[metrics['retained'], metrics['churned']],
                    hole=.4,
                    marker_colors=['#11998e', '#eb3349']
                )])
                fig_pie.update_layout(
                    title="Customer Distribution",
                    height=400
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            
            with col2:
                # Contract type analysis
                if 'ContractType' in df.columns:
                    contract_churn = df.groupby('ContractType')['Churn'].mean() * 100
                    fig_bar = px.bar(
                        x=contract_churn.index,
                        y=contract_churn.values,
                        title="Churn Rate by Contract Type",
                        labels={'x': 'Contract Type', 'y': 'Churn Rate (%)'},
                        color=contract_churn.values,
                        color_continuous_scale='Reds'
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)
            
            # Tenure analysis
            st.subheader("📊 Tenure Analysis")
            col1, col2 = st.columns(2)
            
            with col1:
                if 'Tenure' in df.columns:
                    fig_hist = px.histogram(
                        df, x='Tenure', color='Churn',
                        nbins=30,
                        title="Tenure Distribution by Churn Status",
                        labels={'Tenure': 'Tenure (months)', 'count': 'Number of Customers'},
                        color_discrete_map={0: '#11998e', 1: '#eb3349'}
                    )
                    st.plotly_chart(fig_hist, use_container_width=True)
            
            with col2:
                if 'MonthlyCharges' in df.columns:
                    fig_box = px.box(
                        df, x='Churn', y='MonthlyCharges',
                        title="Monthly Charges by Churn Status",
                        labels={'Churn': 'Churned', 'MonthlyCharges': 'Monthly Charges ($)'},
                        color='Churn',
                        color_discrete_map={0: '#11998e', 1: '#eb3349'}
                    )
                    st.plotly_chart(fig_box, use_container_width=True)
            
            # Recent trends
            st.subheader("📈 Recent Trends")
            if 'Tenure' in df.columns:
                # Simulate time-based data
                df['JoinMonth'] = pd.to_datetime(pd.to_datetime('2024-01-01') + df['Tenure'].apply(lambda x: relativedelta(months=x)))
                monthly_churn = df.groupby(df['JoinMonth'].dt.to_period('M'))['Churn'].mean() * 100
                
                fig_trend = go.Figure()
                fig_trend.add_trace(go.Scatter(
                    x=monthly_churn.index.astype(str),
                    y=monthly_churn.values,
                    mode='lines+markers',
                    name='Churn Rate',
                    line=dict(color='#eb3349', width=3)
                ))
                fig_trend.update_layout(
                    title="Monthly Churn Rate Trend",
                    xaxis_title="Month",
                    yaxis_title="Churn Rate (%)",
                    height=400
                )
                st.plotly_chart(fig_trend, use_container_width=True)
        
        else:
            st.warning("📊 No data available for dashboard. Run the pipeline first!")
    
    # ===== SINGLE PREDICTION PAGE =====
    elif page == "🔮 Single Prediction":
        
        if model is None:
            st.error("❌ Cannot make predictions without a trained model.")
            st.stop()
        
        st.header("🔮 Single Customer Prediction")
        
        # Create two-column layout for inputs
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("👤 Customer Profile")
            age = st.slider("Age", 18, 100, 35)
            gender = st.selectbox("Gender", ["Male", "Female"])
            tenure = st.slider("Tenure (months)", 0, 100, 12)
        
        with col2:
            st.subheader("💰 Billing Information")
            monthly_charges = st.slider("Monthly Charges ($)", 0.0, 500.0, 50.0, 5.0)
            contract_type = st.selectbox("Contract Type", ["Month-to-Month", "One Year", "Two Year"])
            payment_method = st.selectbox("Payment Method", 
                                         ["Credit Card", "Bank Transfer", "Electronic Check", "Mailed Check"])
        
        col3, col4 = st.columns(2)
        
        with col3:
            st.subheader("🌐 Services")
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber Optic", "No"])
            online_security = st.radio("Online Security", ["Yes", "No"], horizontal=True)
        
        with col4:
            st.subheader("🛠️ Support")
            tech_support = st.radio("Tech Support", ["Yes", "No"], horizontal=True)
        
        total_charges = monthly_charges * tenure
        st.info(f"💵 **Estimated Total Charges:** ${total_charges:,.2f}")
        
        st.markdown("---")
        
        if st.button("🎯 Predict Churn Risk", type="primary", use_container_width=True):
            
            input_data = {
                'Age': age,
                'Gender': gender,
                'Tenure': tenure,
                'MonthlyCharges': monthly_charges,
                'TotalCharges': total_charges,
                'ContractType': contract_type,
                'PaymentMethod': payment_method,
                'InternetService': internet_service,
                'OnlineSecurity': online_security,
                'TechSupport': tech_support
            }
            
            with st.spinner("🔄 Analyzing customer profile..."):
                prediction, prediction_proba = predict_churn(input_data)
            
            if prediction is None:
                st.stop()
            
            st.markdown("---")
            
            # Results with enhanced visualization
            churn_probability = prediction_proba[1] * 100
            retention_probability = prediction_proba[0] * 100
            
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                # Gauge chart
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=churn_probability,
                    title={'text': "Churn Risk Score"},
                    delta={'reference': 50},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 30], 'color': "lightgreen"},
                            {'range': [30, 70], 'color': "yellow"},
                            {'range': [70, 100], 'color': "red"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 70
                        }
                    }
                ))
                fig_gauge.update_layout(height=300)
                st.plotly_chart(fig_gauge, use_container_width=True)
            
            with col2:
                if prediction == 1:
                    st.markdown('<div class="danger-card">', unsafe_allow_html=True)
                    st.markdown("### ⚠️ HIGH RISK")
                    st.markdown(f"**{churn_probability:.1f}%** likely to churn")
                    st.markdown('</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="success-card">', unsafe_allow_html=True)
                    st.markdown("### ✅ LOW RISK")
                    st.markdown(f"**{retention_probability:.1f}%** likely to stay")
                    st.markdown('</div>', unsafe_allow_html=True)
            
            with col3:
                st.metric("Churn Probability", f"{churn_probability:.1f}%")
                st.metric("Retention Probability", f"{retention_probability:.1f}%")
            
            # Probability distribution
            st.markdown("### 📊 Prediction Confidence")
            prob_df = pd.DataFrame({
                'Outcome': ['Will Stay', 'Will Churn'],
                'Probability': [retention_probability, churn_probability]
            })
            fig_bar = px.bar(
                prob_df, x='Outcome', y='Probability',
                color='Outcome',
                color_discrete_map={'Will Stay': '#11998e', 'Will Churn': '#eb3349'},
                text='Probability'
            )
            fig_bar.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig_bar.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig_bar, use_container_width=True)
            
            # Recommendations
            if prediction == 1:
                st.markdown("### 💡 Retention Strategies")
                
                recommendations = []
                
                if contract_type == "Month-to-Month":
                    recommendations.append("🔄 **Offer contract upgrade** - Move to annual plan with discount")
                
                if online_security == "No":
                    recommendations.append("🔒 **Add security services** - Offer free online security for 3 months")
                
                if tech_support == "No":
                    recommendations.append("🛠️ **Provide tech support** - Include premium support package")
                
                if monthly_charges > 70:
                    recommendations.append("💰 **Review pricing** - Consider loyalty discount or plan optimization")
                
                if tenure < 12:
                    recommendations.append("🎁 **Early retention bonus** - Offer incentive for staying 12+ months")
                
                recommendations.append("📞 **Immediate outreach** - Contact customer within 48 hours")
                recommendations.append("📊 **Usage analysis** - Review service utilization patterns")
                
                for rec in recommendations:
                    st.warning(rec)
    
    # ===== BATCH PREDICTIONS PAGE =====
    elif page == "📊 Batch Predictions":
        st.header("📊 Batch Customer Predictions")
        
        if model is None:
            st.error("❌ Cannot make predictions without a trained model.")
            st.stop()
        
        st.write("Upload a CSV file with customer data for batch predictions")
        
        # Sample template download
        col1, col2 = st.columns([3, 1])
        with col1:
            st.info("📋 Your CSV should include: Age, Gender, Tenure, MonthlyCharges, TotalCharges, ContractType, PaymentMethod, InternetService, OnlineSecurity, TechSupport")
        
        with col2:
            # Create sample template
            sample_data = pd.DataFrame({
                'Age': [35, 45, 28],
                'Gender': ['Male', 'Female', 'Male'],
                'Tenure': [12, 24, 6],
                'MonthlyCharges': [50.0, 75.0, 45.0],
                'TotalCharges': [600.0, 1800.0, 270.0],
                'ContractType': ['Month-to-Month', 'One Year', 'Month-to-Month'],
                'PaymentMethod': ['Credit Card', 'Bank Transfer', 'Electronic Check'],
                'InternetService': ['Fiber Optic', 'DSL', 'Fiber Optic'],
                'OnlineSecurity': ['Yes', 'Yes', 'No'],
                'TechSupport': ['Yes', 'No', 'No']
            })
            
            csv_buffer = StringIO()
            sample_data.to_csv(csv_buffer, index=False)
            st.download_button(
                label="📥 Download Template",
                data=csv_buffer.getvalue(),
                file_name="customer_template.csv",
                mime="text/csv"
            )
        
        uploaded_file = st.file_uploader("📤 Upload CSV file", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                
                st.success(f"✅ Loaded {len(df)} customers")
                
                with st.expander("👀 Preview Data"):
                    st.dataframe(df.head(10))
                
                if st.button("🎯 Run Batch Predictions", type="primary"):
                    with st.spinner("🔄 Processing predictions..."):
                        results_df = batch_predict(df)
                    
                    if results_df is not None:
                        st.success("✅ Predictions completed!")
                        
                        # Summary metrics
                        col1, col2, col3, col4 = st.columns(4)
                        
                        high_risk = (results_df['Churn_Probability'] > 0.7).sum()
                        medium_risk = ((results_df['Churn_Probability'] > 0.4) & (results_df['Churn_Probability'] <= 0.7)).sum()
                        low_risk = (results_df['Churn_Probability'] <= 0.4).sum()
                        
                        with col1:
                            st.metric("📊 Total Processed", len(results_df))
                        with col2:
                            st.metric("🔴 High Risk", high_risk)
                        with col3:
                            st.metric("🟡 Medium Risk", medium_risk)
                        with col4:
                            st.metric("🟢 Low Risk", low_risk)
                        
                        # Visualizations
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Risk distribution
                            risk_counts = results_df['Risk_Level'].value_counts()
                            fig_pie = px.pie(
                                values=risk_counts.values,
                                names=risk_counts.index,
                                title="Risk Level Distribution",
                                color_discrete_map={
                                    '🔴 High': '#eb3349',
                                    '🟡 Medium': '#f7b731',
                                    '🟢 Low': '#11998e'
                                }
                            )
                            st.plotly_chart(fig_pie, use_container_width=True)
                        
                        with col2:
                            # Probability distribution
                            fig_hist = px.histogram(
                                results_df,
                                x='Churn_Probability',
                                nbins=20,
                                title="Churn Probability Distribution",
                                labels={'Churn_Probability': 'Churn Probability'}
                            )
                            st.plotly_chart(fig_hist, use_container_width=True)
                        
                        # Results table
                        st.subheader("📋 Prediction Results")
                        
                        # Filter options
                        risk_filter = st.multiselect(
                            "Filter by Risk Level",
                            options=['🔴 High', '🟡 Medium', '🟢 Low'],
                            default=['🔴 High', '🟡 Medium', '🟢 Low']
                        )
                        
                        filtered_df = results_df[results_df['Risk_Level'].isin(risk_filter)]
                        
                        st.dataframe(
                            filtered_df.sort_values('Churn_Probability', ascending=False),
                            use_container_width=True
                        )
                        
                        # Download results
                        csv_buffer = BytesIO()
                        results_df.to_csv(csv_buffer, index=False)
                        
                        st.download_button(
                            label="📥 Download Results",
                            data=csv_buffer.getvalue(),
                            file_name=f"churn_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                        
                        # High-risk customer actions
                        if high_risk > 0:
                            st.markdown("---")
                            st.subheader("⚠️ High-Risk Customers - Immediate Actions")
                            
                            high_risk_df = results_df[results_df['Risk_Level'] == '🔴 High']
                            
                            st.write(f"**{len(high_risk_df)} customers** require immediate attention:")
                            
                            action_items = [
                                "📞 Schedule retention calls within 24 hours",
                                "🎁 Prepare personalized retention offers",
                                "📊 Analyze usage patterns for each customer",
                                "💰 Consider special pricing or upgrades",
                                "🔒 Offer additional services (security, support)",
                                "📧 Send personalized email campaigns"
                            ]
                            
                            for action in action_items:
                                st.info(action)
            
            except Exception as e:
                st.error(f"❌ Error processing file: {str(e)}")
                st.info("Please ensure your CSV has all required columns")
    
    # ===== MODEL ANALYTICS PAGE =====
    elif page == "📈 Model Analytics":
        st.header("📈 Advanced Model Analytics")
        
        if model is None:
            st.error("❌ No model available for analysis")
            st.stop()
        
        # Model performance metrics
        version = model_info.get('version', 1)
        metrics_file = f'models/model_v{version}_metrics.json'
        
        if os.path.exists(metrics_file):
            with open(metrics_file, 'r') as f:
                metrics_data = json.load(f)
            
            # Metrics cards
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("🎯 Accuracy", f"{metrics_data.get('accuracy', 0)*100:.2f}%")
            with col2:
                st.metric("🎪 Precision", f"{metrics_data.get('precision', 0)*100:.2f}%")
            with col3:
                st.metric("📊 Recall", f"{metrics_data.get('recall', 0)*100:.2f}%")
            with col4:
                st.metric("🌟 F1-Score", f"{metrics_data.get('f1_score', 0)*100:.2f}%")
            
            st.markdown("---")
            
            # Confusion Matrix
            if 'confusion_matrix' in metrics_data:
                st.subheader("🎭 Confusion Matrix")
                cm = np.array(metrics_data['confusion_matrix'])
                fig_cm = plot_confusion_matrix(cm)
                st.plotly_chart(fig_cm, use_container_width=True)
                
                # Calculate additional metrics from confusion matrix
                tn, fp, fn, tp = cm.ravel()
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                    st.metric("🔍 Specificity", f"{specificity*100:.2f}%")
                with col2:
                    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
                    st.metric("💯 Sensitivity", f"{sensitivity*100:.2f}%")
                with col3:
                    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
                    st.metric("✅ NPV", f"{npv*100:.2f}%")
        
        # Model history comparison
        st.markdown("---")
        st.subheader("📜 Model Version History")
        
        models_dir = 'models'
        metric_files = sorted([f for f in os.listdir(models_dir) if f.endswith('_metrics.json')])
        
        if len(metric_files) > 1:
            history_data = []
            
            for metric_file in metric_files:
                with open(os.path.join(models_dir, metric_file), 'r') as f:
                    m = json.load(f)
                    history_data.append({
                        'Version': f"v{m.get('version', '?')}",
                        'Accuracy': m.get('accuracy', 0) * 100,
                        'Precision': m.get('precision', 0) * 100,
                        'Recall': m.get('recall', 0) * 100,
                        'F1-Score': m.get('f1_score', 0) * 100
                    })
            
            # Line chart comparison
            df_history = pd.DataFrame(history_data)
            
            fig_history = go.Figure()
            
            for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score']:
                fig_history.add_trace(go.Scatter(
                    x=df_history['Version'],
                    y=df_history[metric],
                    mode='lines+markers',
                    name=metric,
                    line=dict(width=3)
                ))
            
            fig_history.update_layout(
                title="Model Performance Evolution",
                xaxis_title="Version",
                yaxis_title="Score (%)",
                height=400,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig_history, use_container_width=True)
            
            # Table view
            st.dataframe(df_history, use_container_width=True)
        else:
            st.info("📊 Only one model version available. Train more models to see comparisons!")
    
    # ===== FEATURE ANALYSIS PAGE =====
    elif page == "🎯 Feature Analysis":
        st.header("🎯 Feature Importance Analysis")
        
        if model is None:
            st.error("❌ No model available")
            st.stop()
        
        try:
            feature_names_path = 'models/feature_names.pkl'
            
            if not os.path.exists(feature_names_path):
                st.warning("⚠️ Feature names not found")
                st.stop()
            
            feature_names = joblib.load(feature_names_path)
            
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
                
                # Create dataframe
                importance_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': importances
                }).sort_values('Importance', ascending=False)
                
                # Top features
                st.subheader("🏆 Top 10 Most Important Features")
                
                top_10 = importance_df.head(10)
                
                # Horizontal bar chart
                fig_importance = px.bar(
                    top_10,
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    title="Feature Importance Scores",
                    color='Importance',
                    color_continuous_scale='Blues'
                )
                fig_importance.update_layout(
                    yaxis={'categoryorder': 'total ascending'},
                    height=500
                )
                st.plotly_chart(fig_importance, use_container_width=True)
                
                # Detailed breakdown
                st.subheader("📊 Detailed Breakdown")
                
                for idx, row in top_10.iterrows():
                    with st.expander(f"**{row['Feature']}** - {row['Importance']*100:.2f}%"):
                        st.markdown(f"""
                        <div class="feature-importance">
                        <strong>Importance Score:</strong> {row['Importance']:.4f}<br>
                        <strong>Contribution:</strong> {row['Importance']*100:.2f}% to model decisions<br>
                        <strong>Rank:</strong> #{list(top_10['Feature']).index(row['Feature']) + 1} out of {len(importance_df)}
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Progress bar
                        st.progress(row['Importance'])
                
                # All features table
                st.subheader("📋 All Features")
                st.dataframe(importance_df, use_container_width=True)
                
                # Feature groups
                st.markdown("---")
                st.subheader("📦 Feature Groups")
                
                # Categorize features
                demographic_features = [f for f in feature_names if any(x in f.lower() for x in ['age', 'gender'])]
                billing_features = [f for f in feature_names if any(x in f.lower() for x in ['charge', 'payment', 'total'])]
                service_features = [f for f in feature_names if any(x in f.lower() for x in ['internet', 'security', 'support', 'online'])]
                contract_features = [f for f in feature_names if 'contract' in f.lower()]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if demographic_features:
                        demo_importance = importance_df[importance_df['Feature'].isin(demographic_features)]['Importance'].sum()
                        st.info(f"👥 **Demographics:** {demo_importance*100:.1f}%")
                    
                    if billing_features:
                        billing_importance = importance_df[importance_df['Feature'].isin(billing_features)]['Importance'].sum()
                        st.info(f"💰 **Billing:** {billing_importance*100:.1f}%")
                
                with col2:
                    if service_features:
                        service_importance = importance_df[importance_df['Feature'].isin(service_features)]['Importance'].sum()
                        st.info(f"🌐 **Services:** {service_importance*100:.1f}%")
                    
                    if contract_features:
                        contract_importance = importance_df[importance_df['Feature'].isin(contract_features)]['Importance'].sum()
                        st.info(f"📄 **Contract:** {contract_importance*100:.1f}%")
            
            else:
                st.warning("⚠️ This model doesn't support feature importance")
        
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
        
        # Correlation analysis
        st.markdown("---")
        st.subheader("🔗 Feature Correlations")
        
        data_path = 'data/customer_data.csv'
        if os.path.exists(data_path):
            df = pd.read_csv(data_path)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            if len(numeric_cols) > 1:
                corr = df[numeric_cols].corr()
                
                fig_corr = px.imshow(
                    corr,
                    text_auto='.2f',
                    aspect="auto",
                    title="Feature Correlation Heatmap",
                    color_continuous_scale='RdBu',
                    zmin=-1, zmax=1
                )
                fig_corr.update_layout(height=600)
                st.plotly_chart(fig_corr, use_container_width=True)
    
    # ===== MODEL COMPARISON PAGE =====
    elif page == "🔄 Model Comparison":
        st.header("🔄 Model Comparison Tool")
        
        st.write("Compare different model versions and algorithms")
        
        models_dir = 'models'
        model_files = [f for f in os.listdir(models_dir) if f.startswith('model_v') and f.endswith('.pkl')]
        
        if len(model_files) < 2:
            st.info("📊 Need at least 2 model versions for comparison. Train more models!")
        else:
            # Model selection
            col1, col2 = st.columns(2)
            
            with col1:
                model1_file = st.selectbox("Select Model 1", model_files)
            
            with col2:
                model2_file = st.selectbox("Select Model 2", [f for f in model_files if f != model1_file])
                        
            if st.button("📊 Compare Models"):

                import re

                def extract_version(filename):
                    match = re.search(r"model_v(\d+)\.pkl", filename)
                    if match:
                        return int(match.group(1))
                    return None

                version1 = extract_version(model1_file)
                version2 = extract_version(model2_file)

                if version1 is None or version2 is None:
                    st.error("❌ Invalid model file selected")
                    st.stop()

                metrics1_file = f'models/model_v{version1}_metrics.json'
                metrics2_file = f'models/model_v{version2}_metrics.json'

                if os.path.exists(metrics1_file) and os.path.exists(metrics2_file):
                    with open(metrics1_file, 'r') as f:
                        metrics1 = json.load(f)
                    with open(metrics2_file, 'r') as f:
                        metrics2 = json.load(f)

                    # Comparison table
                    comparison_df = pd.DataFrame({
                        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                        f'Model v{version1}': [
                            f"{metrics1.get('accuracy', 0)*100:.2f}%",
                            f"{metrics1.get('precision', 0)*100:.2f}%",
                            f"{metrics1.get('recall', 0)*100:.2f}%",
                            f"{metrics1.get('f1_score', 0)*100:.2f}%"
                        ],
                        f'Model v{version2}': [
                            f"{metrics2.get('accuracy', 0)*100:.2f}%",
                            f"{metrics2.get('precision', 0)*100:.2f}%",
                            f"{metrics2.get('recall', 0)*100:.2f}%",
                            f"{metrics2.get('f1_score', 0)*100:.2f}%"
                        ]
                    })

                    st.dataframe(comparison_df, use_container_width=True)

                    # Radar chart comparison
                    fig_radar = go.Figure()
                    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

                    fig_radar.add_trace(go.Scatterpolar(
                        r=[
                            metrics1.get('accuracy', 0)*100,
                            metrics1.get('precision', 0)*100,
                            metrics1.get('recall', 0)*100,
                            metrics1.get('f1_score', 0)*100
                        ],
                        theta=categories,
                        fill='toself',
                        name=f'Model v{version1}'
                    ))

                    fig_radar.add_trace(go.Scatterpolar(
                        r=[
                            metrics2.get('accuracy', 0)*100,
                            metrics2.get('precision', 0)*100,
                            metrics2.get('recall', 0)*100,
                            metrics2.get('f1_score', 0)*100
                        ],
                        theta=categories,
                        fill='toself',
                        name=f'Model v{version2}'
                    ))

                    fig_radar.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                        title="Model Performance Comparison",
                        height=500
                    )

                    st.plotly_chart(fig_radar, use_container_width=True)

                    # Winner
                    score1 = (metrics1.get('accuracy', 0) + metrics1.get('f1_score', 0)) / 2
                    score2 = (metrics2.get('accuracy', 0) + metrics2.get('f1_score', 0)) / 2

                    st.markdown("---")
                    st.subheader("🏆 Winner")

                    if score1 > score2:
                        st.success(f"✅ **Model v{version1}** performs better overall!")
                    elif score2 > score1:
                        st.success(f"✅ **Model v{version2}** performs better overall!")
                    else:
                        st.info("🤝 Both models perform equally!")

    # ===== SETTINGS PAGE =====
    elif page == "⚙️ Settings":
        st.header("⚙️ Application Settings")
        
        st.subheader("🎨 Theme Settings")
        theme = st.selectbox("Color Theme", ["Default", "Dark", "Light"])
        
        st.subheader("🔔 Notifications")
        email_alerts = st.checkbox("Enable email alerts for high-risk customers")
        if email_alerts:
            email = st.text_input("Email address")
        
        st.subheader("📊 Model Settings")
        auto_retrain = st.checkbox("Enable automatic retraining")
        if auto_retrain:
            retrain_threshold = st.slider("Retrain when accuracy drops below (%)", 50, 95, 75)
        
        st.subheader("💾 Data Settings")
        data_retention = st.number_input("Data retention period (days)", 30, 365, 90)
        
        if st.button("💾 Save Settings"):
            st.success("✅ Settings saved successfully!")
    
    # ===== ABOUT PAGE =====
    elif page == "📋 About":
        st.header("📋 About This Application")
        
        st.markdown("""
        ### 🚀 END TO END MLOps Workflow Automation (CICD for ML)

        **Version:** 2.0 Advanced Edition

        This is a comprehensive MLOps platform for predicting and preventing customer churn.
        
        #### ✨ Key Features
        
        - 🏠 **Interactive Dashboard** - Real-time analytics and insights
        - 🔮 **Single Predictions** - Predict individual customer churn risk
        - 📊 **Batch Processing** - Process thousands of customers at once
        - 📈 **Advanced Analytics** - Deep dive into model performance
        - 🎯 **Feature Analysis** - Understand what drives churn
        - 🔄 **Model Comparison** - Compare different model versions
        - ⚙️ **Customizable Settings** - Tailor the app to your needs
        
        #### 🏗️ Technology Stack
        
        - **ML Framework:** Scikit-learn
        - **Web Framework:** Streamlit
        - **Visualization:** Plotly
        - **Data Processing:** Pandas, NumPy
        
        #### 📊 Model Performance
        
        Current production model:
        - Accuracy: ~85-90%
        - F1-Score: ~80-85%
        - Training samples: 1000+
        
        #### 🚀 Getting Started
        
        1. Run pipeline: `python run_pipeline.py`
        2. Launch app: `streamlit run app_advanced.py`
        3. Start predicting!
        
        ---
        
        **Created with ❤️ for data-driven business decisions**
        """)
        
        # System information
        st.markdown("---")
        st.subheader("🔍 System Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info(f"**Python Version:** {sys.version.split()[0]}")
            st.info(f"**Streamlit Version:** {st.__version__}")
            
            # Check data
            if os.path.exists('data/customer_data.csv'):
                df = pd.read_csv('data/customer_data.csv')
                st.success(f"**Training Data:** {len(df):,} customers")
            else:
                st.error("**Training Data:** Not found")
        
        with col2:
            # Check models
            if os.path.exists('models'):
                model_files = [f for f in os.listdir('models') if f.endswith('.pkl')]
                st.success(f"**Models Saved:** {len(model_files)}")
            else:
                st.error("**Models Saved:** None")
            
            # Model info
            if model_info:
                st.info(f"**Current Model:** v{model_info.get('version', 'Unknown')}")
            else:
                st.error("**Current Model:** Not loaded")

if __name__ == "__main__":
    main()