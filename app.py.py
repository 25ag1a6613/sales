
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Page configuration
st.set_page_config(
    page_title="Sales Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sales Sentiment Analysis Dashboard")
st.write(
    "Analyze customer feedback and understand sales "
    "performance using Sentiment Analysis."
)

# Initialize sentiment analyzer
analyzer = SentimentIntensityAnalyzer()

# Sample sales dataset
def create_sample_data():
    data = {
        "Customer_ID": range(101, 116),
        "Product": [
            "Laptop", "Mobile", "Headphones", "Laptop",
            "Tablet", "Mobile", "Smart Watch",
            "Headphones", "Laptop", "Tablet",
            "Mobile", "Smart Watch", "Laptop",
            "Headphones", "Tablet"
        ],
        "Sales": [
            65000, 25000, 3000, 72000, 18000,
            22000, 5000, 2500, 68000, 20000,
            27000, 4500, 75000, 3500, 16000
        ],
        "Feedback": [
            "Excellent product! Very satisfied.",
            "Good quality and value for money.",
            "The sound quality is amazing.",
            "Very disappointed with the battery.",
            "Average product, nothing special.",
            "Amazing phone with great features.",
            "Not worth the price.",
            "Poor sound quality and bad experience.",
            "Excellent performance and fast delivery.",
            "Product is okay, but delivery was late.",
            "Absolutely love this mobile!",
            "Worst purchase ever.",
            "Very happy with the product.",
            "Decent quality for the price.",
            "Terrible experience. Not recommended."
        ]
    }

    return pd.DataFrame(data)


# Sidebar
st.sidebar.header("Dataset Options")

option = st.sidebar.radio(
    "Choose Dataset",
    ["Sample Dataset", "Upload CSV Dataset"]
)

# Load dataset
if option == "Sample Dataset":
    df = create_sample_data()

else:
    uploaded_file = st.sidebar.file_uploader(
        "Upload Sales CSV",
        type=["csv"]
    )

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.info("Please upload a CSV file.")
        st.stop()


# Validate required columns
required_columns = ["Product", "Sales", "Feedback"]

if not all(col in df.columns for col in required_columns):
    st.error(
        "Dataset must contain Product, Sales and Feedback columns."
    )
    st.stop()

df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
df["Feedback"] = df["Feedback"].fillna("").astype(str)

df = df.dropna(subset=["Sales"]).copy()

# Sentiment analysis
def analyze_sentiment(text):
    score = analyzer.polarity_scores(text)["compound"]

    if score >= 0.05:
        sentiment = "Positive"
    elif score <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    return pd.Series([score, sentiment])


df[["Sentiment_Score", "Sentiment"]] = (
    df["Feedback"].apply(analyze_sentiment)
)

# Dashboard metrics
st.subheader("📌 Sales Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Sales", f"₹{df['Sales'].sum():,.0f}")
col2.metric("Total Orders", len(df))
col3.metric("Average Sales", f"₹{df['Sales'].mean():,.0f}")
col4.metric("Positive Reviews", 
            f"{(df['Sentiment'] == 'Positive').sum()}")

st.divider()

# Dataset display
st.subheader("📋 Sales Dataset")
st.dataframe(df, use_container_width=True)

# Sentiment distribution
st.subheader("😊 Sentiment Distribution")

sentiment_counts = df["Sentiment"].value_counts()

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    sentiment_counts.plot(
        kind="pie",
        autopct="%1.1f%%",
        ax=ax
    )
    ax.set_ylabel("")
    ax.set_title("Customer Sentiment")
    st.pyplot(fig)
    plt.close(fig)

with col2:
    fig, ax = plt.subplots()
    sentiment_counts.plot(
        kind="bar",
        ax=ax
    )
    ax.set_title("Sentiment Count")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Reviews")
    st.pyplot(fig)
    plt.close(fig)

# Sales by sentiment
st.subheader("💰 Sales by Sentiment")

sales_sentiment = df.groupby(
    "Sentiment"
)["Sales"].sum()

st.bar_chart(sales_sentiment)

# Product-wise sales
st.subheader("📦 Product-wise Sales")

product_sales = df.groupby(
    "Product"
)["Sales"].sum().sort_values(ascending=False)

st.bar_chart(product_sales)

# Customer feedback
st.subheader("💬 Customer Feedback Analysis")

selected_sentiment = st.selectbox(
    "Filter by Sentiment",
    ["All", "Positive", "Negative", "Neutral"]
)

if selected_sentiment == "All":
    filtered_df = df
else:
    filtered_df = df[
        df["Sentiment"] == selected_sentiment
    ]

st.dataframe(
    filtered_df[
        ["Product", "Sales", "Feedback",
         "Sentiment", "Sentiment_Score"]
    ],
    use_container_width=True
)

# Download results
st.subheader("📥 Download Results")

csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Analyzed Dataset",
    data=csv,
    file_name="sales_sentiment_analysis.csv",
    mime="text/csv"
)

st.success("Sentiment Analysis Completed Successfully!")
