import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="Supply Chain Dashboard")

df = pd.read_csv("DataCoSupplyChainDataset.csv", encoding="latin1")

tabs = st.tabs(["Home", "Dashboard", "Data Sample & Aggregation", "Data Overview", "Product Analysis",
                "Customer Segmentation", "Supplier Analysis", "Logistics Analysis", "Diagnostic Analytics"])

# ========== HOME TAB ==========
with tabs[0]:
    st.title("Supply Chain Analytics Dashboard")
    st.write("Welcome to the Supply Chain Analytics Platform")

    st.subheader("Key Solutions")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.write("*Predictive Analytics*")
        st.write("AI-powered forecasting")
    with col2:
        st.write("*Sustainability*")
        st.write("Carbon monitoring")
    with col3:
        st.write("*Real-Time Visibility*")
        st.write("IoT integration")
    with col4:
        st.write("*Risk Management*")
        st.write("Advanced analytics")

    st.subheader("Market Insights")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("AI Adoption", "78%", "Fortune 500 companies")
    with col2:
        st.metric("Carbon Tracking", "85%", "Monitoring impact")
    with col3:
        st.metric("IoT Integration", "92%", "Real-time visibility")

    st.subheader("Market Growth")
    years = [2021, 2022, 2023, 2024, 2025]
    market_size = [12.5, 15.8, 19.4, 24.2, 30.1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=years, y=market_size, mode='lines+markers'))
    fig.update_layout(title='Market Size (Billion USD)', xaxis_title='Year', yaxis_title='Market Size ($B)',
                      height=400)
    st.plotly_chart(fig, use_container_width=True, key='home_market_growth')

# ========== DASHBOARD TAB ==========
with tabs[1]:
    st.title("Supply Chain Dashboard")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Orders", f"{len(df):,}")
    col2.metric("Total Revenue", f"${df['Order Item Total'].sum():,.2f}")
    col3.metric("Avg Order Value", f"${df['Order Item Total'].mean():.2f}")

    agg = df.groupby('Product Name')['Order Item Total'].sum().reset_index()
    st.subheader("Revenue by Product Name")
    fig = px.pie(agg, values='Order Item Total', names='Product Name')
    st.plotly_chart(fig, use_container_width=True, key='dashboard_pie')

    st.subheader("Top 10 Products")
    top_products = agg.sort_values(by='Order Item Total', ascending=False).head(10)
    st.dataframe(top_products, use_container_width=True)
    fig2 = px.bar(top_products, x='Product Name', y='Order Item Total')
    st.plotly_chart(fig2, use_container_width=True, key='dashboard_bar')

# ========== DATA SAMPLE TAB ==========
with tabs[2]:
    st.title("Revenue Analysis")
    st.subheader("Raw Data Sample")
    st.dataframe(df.head(20), use_container_width=True)

    revenue_by_product = df.groupby('Product Name')['Order Item Total'].sum().reset_index()
    st.subheader("Aggregated Revenue")
    st.dataframe(revenue_by_product, use_container_width=True)

    if not revenue_by_product.empty:
        fig = px.pie(revenue_by_product, values='Order Item Total', names='Product Name')
        st.plotly_chart(fig, use_container_width=True, key='sample_pie')

# ========== DATA OVERVIEW TAB ==========
with tabs[3]:
    st.title("Data Overview")
    st.subheader("Statistics")
    st.write(df.describe())
    st.subheader("Sample Data")
    st.dataframe(df.head(20), use_container_width=True)
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", len(df))
    col2.metric("Total Columns", len(df.columns))
    col3.metric("Memory", f"{df.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB")

# ========== PRODUCT ANALYSIS TAB ==========
with tabs[4]:
    st.title("Product Analysis")
    top_products = df.groupby('Product Name')['Order Item Total'].sum().reset_index().sort_values(
        by='Order Item Total', ascending=False).head(10)
    st.dataframe(top_products, use_container_width=True)
    fig = px.bar(top_products, x='Product Name', y='Order Item Total')
    st.plotly_chart(fig, use_container_width=True, key='product_bar')

# ========== CUSTOMER SEGMENTATION TAB ==========
with tabs[5]:
    st.title("Customer Segmentation")
    if "Customer Segment" in df.columns:
        cust_seg = df.groupby('Customer Segment')['Order Item Total'].sum().reset_index()
        fig = px.pie(cust_seg, values='Order Item Total', names='Customer Segment')
        st.plotly_chart(fig, use_container_width=True, key='customer_pie')
        st.dataframe(cust_seg, use_container_width=True)
    else:
        st.warning("Customer Segment column not found!")

# ========== SUPPLIER ANALYSIS TAB ==========
with tabs[6]:
    st.title("Supplier Analysis")

    if "Category Name" in df.columns:
        st.info("Analyzing by Category Name")

        category_revenue = df.groupby('Category Name')['Order Item Total'].sum().reset_index().sort_values(
            by='Order Item Total', ascending=False)

        st.subheader("Revenue by Category")
        st.dataframe(category_revenue, use_container_width=True)

        fig_pie = px.pie(category_revenue, values='Order Item Total', names='Category Name',
                         title="Category Revenue Distribution")
        st.plotly_chart(fig_pie, use_container_width=True, key='supplier_pie')

        top_categories = category_revenue.head(10)
        fig_bar = px.bar(top_categories, x='Category Name', y='Order Item Total',
                         title="Top 10 Categories by Revenue")
        st.plotly_chart(fig_bar, use_container_width=True, key='supplier_bar')

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Categories", df['Category Name'].nunique())
        col2.metric("Top Category Revenue", f"${category_revenue['Order Item Total'].iloc[0]:,.2f}")
        col3.metric("Avg Revenue per Category", f"${category_revenue['Order Item Total'].mean():,.2f}")
    else:
        st.warning("Category Name column not found in dataset!")

# ========== LOGISTICS ANALYSIS TAB ==========
with tabs[7]:
    st.title("Logistics Analysis")
    if "Days for shipping (real)" in df.columns and "Product Name" in df.columns:
        logistics = df.groupby('Product Name')['Days for shipping (real)'].mean().reset_index().head(15)
        st.subheader("Average Shipping Days by Product")
        st.dataframe(logistics, use_container_width=True)
        fig = px.bar(logistics, x='Product Name', y='Days for shipping (real)',
                     title="Avg Shipping Days by Product")
        st.plotly_chart(fig, use_container_width=True, key='logistics_bar')

        col1, col2, col3 = st.columns(3)
        col1.metric("Avg Shipping Days", f"{df['Days for shipping (real)'].mean():.2f}")
        col2.metric("Min Shipping Days", f"{df['Days for shipping (real)'].min():.0f}")
        col3.metric("Max Shipping Days", f"{df['Days for shipping (real)'].max():.0f}")
    else:
        st.warning("Logistics columns not found in dataset!")

# ========== DIAGNOSTIC ANALYTICS TAB ==========
with tabs[8]:
    st.title("Diagnostic Analytics")
    st.info("Advanced root-cause and correlation analytics")

    st.subheader("Correlation Analysis")
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    if len(numeric_cols) > 1:
        corr_data = df[numeric_cols].corr()
        fig = px.imshow(corr_data, labels=dict(color="Correlation"), title="Correlation Heatmap")
        st.plotly_chart(fig, use_container_width=True, key='diagnostic_heatmap')

    st.subheader("Key Diagnostic Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Products", df['Product Name'].nunique())
    col2.metric("Unique Customers", df['Customer Id'].nunique() if 'Customer Id' in df.columns else "N/A")
    col3.metric("Avg Profit Ratio",
                f"{df['Benefit per order'].mean():.2f}" if 'Benefit per order' in df.columns else "N/A")
    col4.metric("Total Transactions", len(df))

    st.subheader("Dataset Quality Check")
    missing_data = df.isnull().sum()
    missing_df = pd.DataFrame({'Column': missing_data.index, 'Missing Values': missing_data.values})
    missing_df = missing_df[missing_df['Missing Values'] > 0].sort_values('Missing Values', ascending=False)
    if not missing_df.empty:
        st.dataframe(missing_df, use_container_width=True)
    else:
        st.success("No missing values detected in the dataset!")