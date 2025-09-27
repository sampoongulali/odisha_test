# src/dashboard.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt




@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/merged_registry_health.csv", parse_dates=["date"], dayfirst=False, low_memory=False)
    df['year_month'] = df['date'].dt.to_period('M').astype(str)
    return df

def main():
    st.set_page_config(page_title="BSKY - Dashboard", layout="wide")
    st.title("BSKY - Health Transactions Dashboard")

    df = load_data()

    # Sidebar filters
    st.sidebar.header("Filters")
    districts = sorted(df['district_name'].dropna().unique())
    sel_district = st.sidebar.multiselect("Select districts", options=districts, default=districts)
    date_min = df['date'].min()
    date_max = df['date'].max()
    sel_date = st.sidebar.date_input("Date range", [date_min, date_max])

    # Filter data
    mask = df['district_name'].isin(sel_district)
    mask &= (df['date'] >= pd.to_datetime(sel_date[0])) & (df['date'] <= pd.to_datetime(sel_date[1]))
    dff = df[mask]

    if dff.empty:
        st.warning("No data available for selected filters.")
        return

    # Metrics
    st.metric("Total claims", f"{len(dff):,}")
    st.metric("Unique patients", f"{dff['ayushman_id'].nunique():,}")
    st.metric("Total spend", f"Rs {dff['claim_amount'].sum():,.0f}")

    # Top procedures
    st.subheader("Top procedures")
    top_procs = dff['procedure'].value_counts().head(10).rename_axis('procedure').reset_index(name='count')
    st.table(top_procs)

    # Spending over time
    st.subheader("Spending over time")
    agg_spend = dff.groupby('year_month', as_index=False).agg(total_spend=('claim_amount', 'sum'))
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(agg_spend['year_month'], agg_spend['total_spend'], marker='o')
    ax.set_xticks(agg_spend['year_month'][::max(1, len(agg_spend)//10)])
    plt.xticks(rotation=45)
    plt.ylabel("Total Spend (Rs)")
    st.pyplot(fig)

    # Claim acceptance rate
    st.subheader("Claim acceptance by month")
    by_month = dff.groupby('year_month', as_index=False).agg(
        acceptance_rate=('claim_status', lambda x: (x=='Approved').mean())
    )
    fig2, ax2 = plt.subplots(figsize=(10, 3))
    ax2.plot(by_month['year_month'], by_month['acceptance_rate'], marker='o', color='green')
    ax2.set_xticks(by_month['year_month'][::max(1, len(by_month)//10)])
    plt.xticks(rotation=45)
    plt.ylabel("Acceptance Rate")
    st.pyplot(fig2)
    df = pd.read_csv("data/processed/merged_registry_health.csv", low_memory=False)
    print(df['district_name'].value_counts())

    # Download filtered data
    st.subheader("Download filtered data")
    csv = dff.to_csv(index=False).encode('utf-8')
    st.download_button("Download CSV", csv, file_name="filtered_transactions.csv", mime="text/csv")

if __name__ == "__main__":
    main()
