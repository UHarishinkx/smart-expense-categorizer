"""
Streamlit Web Application for Smart Expense Categorizer
Interactive demo for classifying transaction texts
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from prediction import ExpensePredictor
import plotly.graph_objects as go
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Smart Expense Categorizer",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 10px 0;
        color: #000000;
    }
    .prediction-box h3 {
        color: #1f77b4;
        margin-bottom: 10px;
    }
    .prediction-box p {
        color: #333333;
        font-size: 1.1rem;
        margin: 5px 0;
    }
    .confidence-high {
        color: #28a745;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_predictor():
    """
    Load predictor model (cached for performance)
    """
    try:
        # Get absolute path to models directory
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(current_dir, 'models')
        predictor = ExpensePredictor(model_dir=model_dir)
        return predictor
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def get_confidence_class(confidence):
    """
    Get CSS class based on confidence level
    """
    if confidence >= 0.7:
        return "confidence-high"
    elif confidence >= 0.4:
        return "confidence-medium"
    else:
        return "confidence-low"


def plot_probability_chart(probabilities):
    """
    Create interactive bar chart of category probabilities
    """
    categories = list(probabilities.keys())
    probs = list(probabilities.values())

    fig = go.Figure(data=[
        go.Bar(
            x=probs,
            y=categories,
            orientation='h',
            marker=dict(
                color=probs,
                colorscale='Blues',
                showscale=False
            ),
            text=[f'{p:.1%}' for p in probs],
            textposition='auto',
        )
    ])

    fig.update_layout(
        title="Category Probability Distribution",
        xaxis_title="Probability",
        yaxis_title="Category",
        height=400,
        xaxis=dict(tickformat='.0%'),
        yaxis=dict(categoryorder='total ascending')
    )

    return fig


def main():
    """
    Main application
    """
    # Header
    st.markdown('<div class="main-header">Smart Expense Categorizer</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Automatically classify your transaction messages using Machine Learning</div>',
                unsafe_allow_html=True)

    # Load predictor
    predictor = load_predictor()

    if predictor is None:
        st.error("Failed to load the prediction model. Please ensure model files are present in the 'models' directory.")
        return

    # Sidebar
    st.sidebar.header("About")
    st.sidebar.info(
        "This application uses a Logistic Regression model trained on TF-IDF features "
        "to classify transaction messages into expense categories.\n\n"
        "**Categories:**\n"
        "- Food\n"
        "- Travel\n"
        "- Shopping\n"
        "- Entertainment\n"
        "- Bills\n"
        "- Healthcare\n"
        "- Education\n"
        "- Other"
    )

    st.sidebar.header("Model Information")
    st.sidebar.markdown("""
    **Technique:** TF-IDF + Logistic Regression
    **Features:** Text vectorization + numerical features
    **Training Samples:** 100 Indian transaction messages
    """)

    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["Single Prediction", "Batch Prediction", "Examples"])

    with tab1:
        st.header("Classify a Single Transaction")

        col1, col2 = st.columns([3, 1])

        with col1:
            transaction_text = st.text_input(
                "Enter transaction text:",
                placeholder="e.g., Swiggy food delivery Rs 450",
                help="Enter the transaction message as you would receive in SMS"
            )

        with col2:
            amount_input = st.number_input(
                "Amount (optional):",
                min_value=0,
                value=0,
                help="Leave as 0 for auto-extraction"
            )

        if st.button("Classify Transaction", type="primary"):
            if transaction_text:
                with st.spinner("Analyzing transaction..."):
                    # Get prediction
                    amount = amount_input if amount_input > 0 else None
                    result = predictor.predict_with_explanation(transaction_text, amount, top_features=5)

                    # Display results
                    st.markdown("### Prediction Results")

                    # Main prediction box
                    confidence_class = get_confidence_class(result['confidence'])
                    st.markdown(f"""
                    <div class="prediction-box">
                        <h3>Category: {result['predicted_category']}</h3>
                        <p class="{confidence_class}">Confidence: {result['confidence']:.1%}</p>
                        <p>Amount: Rs {result['amount']}</p>
                    </div>
                    """, unsafe_allow_html=True)

                    # Two columns for detailed info
                    col1, col2 = st.columns(2)

                    with col1:
                        st.subheader("Top 3 Predictions")
                        for i, (cat, prob) in enumerate(result['top_3_predictions'], 1):
                            st.write(f"{i}. **{cat}**: {prob:.1%}")

                    with col2:
                        st.subheader("Processing Info")
                        st.write(f"**Processed Text:** {result['explanation']['processed_text']}")
                        st.write(f"**Keywords:** {', '.join(result['explanation']['keywords_found'])}")

                    # Probability chart
                    st.subheader("Probability Distribution")
                    fig = plot_probability_chart(result['all_probabilities'])
                    st.plotly_chart(fig, use_container_width=True)

                    # Feature importance
                    with st.expander("View Feature Contributions"):
                        st.write("Top features that influenced this prediction:")
                        feature_data = []
                        for feat in result['explanation']['top_contributing_features']:
                            feature_data.append({
                                'Feature': feat['feature'],
                                'Contribution': f"{feat['contribution']:.4f}"
                            })
                        st.table(pd.DataFrame(feature_data))

            else:
                st.warning("Please enter a transaction text")

    with tab2:
        st.header("Batch Classification")
        st.write("Classify multiple transactions at once")

        # Text area for batch input
        batch_input = st.text_area(
            "Enter transactions (one per line):",
            placeholder="Swiggy Rs 450\nUber ride Rs 250\nAmazon shopping Rs 1500",
            height=200
        )

        if st.button("Classify Batch", type="primary"):
            if batch_input:
                transactions = [line.strip() for line in batch_input.split('\n') if line.strip()]

                with st.spinner(f"Processing {len(transactions)} transactions..."):
                    results = predictor.predict_batch(transactions)

                    st.success(f"Successfully classified {len(transactions)} transactions")

                    # Display results table
                    st.dataframe(
                        results.style.format({
                            'amount': 'Rs {:.0f}',
                            'confidence': '{:.1%}'
                        }),
                        use_container_width=True
                    )

                    # Category distribution chart
                    st.subheader("Category Distribution")
                    category_counts = results['predicted_category'].value_counts()

                    fig = px.pie(
                        values=category_counts.values,
                        names=category_counts.index,
                        title="Distribution of Expense Categories"
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Download option
                    csv = results.to_csv(index=False)
                    st.download_button(
                        label="Download Results as CSV",
                        data=csv,
                        file_name="expense_predictions.csv",
                        mime="text/csv"
                    )
            else:
                st.warning("Please enter at least one transaction")

    with tab3:
        st.header("Example Transactions")
        st.write("Sample transactions demonstrating different expense categories. Copy any example to test in the Single Prediction tab.")

        examples = {
            'Food': [
                "Swiggy food delivery Rs 450",
                "Zomato order Rs 350",
                "Dominos pizza Rs 599"
            ],
            'Travel': [
                "Uber ride to airport Rs 850",
                "Ola cab Rs 180",
                "IRCTC train ticket Rs 1200"
            ],
            'Shopping': [
                "Amazon purchase Rs 2500",
                "Flipkart order Rs 1899",
                "Myntra clothing Rs 1500"
            ],
            'Entertainment': [
                "BookMyShow movie tickets Rs 600",
                "Netflix subscription Rs 649",
                "Spotify premium Rs 119"
            ],
            'Bills': [
                "Electricity Bill Rs 2500",
                "Mobile Recharge Rs 399",
                "Jio Recharge Rs 299"
            ],
            'Healthcare': [
                "Apollo Pharmacy Rs 450",
                "1mg medicine order Rs 680",
                "Lab Test Rs 1200"
            ],
            'Education': [
                "Udemy course Rs 799",
                "School Fees Rs 15000",
                "Book Purchase Rs 650"
            ],
            'Other': [
                "ATM Withdrawal Rs 5000",
                "Petrol Pump Rs 2000",
                "Salon Rs 500"
            ]
        }

        for category, transactions in examples.items():
            with st.expander(f"{category} Examples"):
                for trans in transactions:
                    st.code(trans, language=None)

    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "Smart Expense Categorizer | Built with Streamlit and Scikit-learn"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
