from __future__ import annotations
import sys
import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# dashboard.py - Fixed Dashboard with Proper Sentiment Analysis

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Backend imports - CORRECTED
try:
    from rag import (
        connect_google_sheet,
        get_all_vectorstore_coverage,
        get_category_coverage_report,
        send_intelligent_alert,
        notification_system
    )
    RAG_AVAILABLE = True
except Exception as e:
    st.warning(f"RAG module not fully available: {e}")
    RAG_AVAILABLE = False
# After imports
if not st.session_state.get("is_authed") and not st.session_state.get("user_email"):
    st.error("⚠️ Please sign in to access this page")
    if st.button("🏠 Back to Login", type="primary"):
        st.switch_page("app.py")
    st.stop()
st.markdown("<h1 style='text-align: center; color: #1f77b4;'>🎫 Smart Support Desk</h1>", 
            unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: gray;'>AI-Powered Customer Support System</p>",
            unsafe_allow_html=True)
st.divider()
with st.sidebar:
    st.header("🧭 Navigation")
    if st.button("💬 Chat", use_container_width=True):
        st.switch_page("pages/chat.py")
    if st.button("📋 My Tickets", use_container_width=True):
        st.switch_page("pages/tickets.py")
    if st.button("📊 Analytics", use_container_width=True):
        st.switch_page("pages/dashboard.py")
    st.divider()

# Page configuration
st.set_page_config(
    page_title="Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# CUSTOM CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: #f0f2f6;
        padding: 2rem;
    }
    
    .metric-card {
        background: white;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        border-left: 4px solid #667eea;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 40px rgba(0,0,0,0.15);
    }
    
    h1 {
        color: #1f2937;
        font-weight: 700;
        margin-bottom: 2rem;
    }
    
    h2, h3 {
        color: #374151;
        font-weight: 600;
    }
    
    [data-testid="stMetricValue"] {
        font-size: 2.5rem;
        font-weight: 700;
        color: #667eea;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 0.9rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .stPlotlyChart {
        background: white;
        border-radius: 16px;
        padding: 1rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    }
    
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(102,126,234,0.3), transparent);
        margin: 2rem 0;
    }
    
    .info-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 12px;
        color: white;
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.3);
    }
    
    .alert-card {
        background: #fef3c7;
        border-left: 4px solid #f59e0b;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
    }
    
    .alert-card-high {
        background: #fee2e2;
        border-left: 4px solid #ef4444;
    }
</style>
""", unsafe_allow_html=True)

# TITLE
st.markdown("<h1>🚀 AI-Powered Analytics Dashboard</h1>", unsafe_allow_html=True)

# Refresh info
col_info, col_refresh = st.columns([5, 1])
with col_info:
    st.markdown(f"""
    <div class="info-card">
        📅 Last refreshed: <strong>{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</strong>
    </div>
    """, unsafe_allow_html=True)

with col_refresh:
    if st.button("🔄 Refresh", use_container_width=True):
        st.rerun()

st.divider()

# ✅ FIXED: Load ticket data with proper sentiment handling
def load_ticket_data():
    """Load and clean ticket data with FIXED sentiment reading"""
    try:
        sheet = connect_google_sheet("Ticket")
        if not sheet:
            print("❌ Cannot connect to Google Sheet")
            return pd.DataFrame()
        
        records = sheet.get_all_records()
        if not records:
            print("⚠️ No records found in sheet")
            return pd.DataFrame()
        
        df = pd.DataFrame(records)
        print(f"\n{'='*70}")
        print(f"✅ Loaded {len(df)} records from sheet")
        print(f"📊 Raw columns: {df.columns.tolist()}")
        
        # Strip whitespace from column names
        df.columns = df.columns.str.strip()
        print(f"✅ Cleaned columns: {df.columns.tolist()}")
        
        # Handle timestamp column variations
        timestamp_cols = ["Ticket Timestamp", "ticket_timestamp", "timestamp", "Timestamp"]
        for col in timestamp_cols:
            if col in df.columns and col != "Ticket Timestamp":
                df.rename(columns={col: "Ticket Timestamp"}, inplace=True)
                print(f"✅ Renamed '{col}' to 'Ticket Timestamp'")
                break
        
        # Ensure required columns exist
        required_cols = {
            "ticket_id": "",
            "ticket_by": "",
            "ticket_category": "Other",
            "ticket_content": "",
            "ticket_status": "Open",
            "Ticket Timestamp": "",
            "Suggested Article": "",
            "Feedback": "",
            "Sentiment": "Neutral"
        }
        
        for col, default_val in required_cols.items():
            if col not in df.columns:
                df[col] = default_val
                print(f"⚠️ Added missing column: {col}")
        
        # ✅ CRITICAL FIX: Parse timestamp BEFORE filtering
        if "Ticket Timestamp" in df.columns:
            df["Ticket Timestamp"] = pd.to_datetime(df["Ticket Timestamp"], errors='coerce')
        
        # ✅ CRITICAL FIX: Properly normalize Sentiment (preserve original values)
        print(f"\n📊 SENTIMENT ANALYSIS:")
        print(f"Raw Sentiment values: {df['Sentiment'].unique()}")
        
        # Convert to string and strip whitespace
        df["Sentiment"] = df["Sentiment"].astype(str).str.strip()
        
        # ✅ FIX: Case-insensitive normalization that preserves valid sentiments
        def normalize_sentiment(val):
            val_lower = val.lower()
            if val_lower in ['positive', 'pos']:
                return 'Positive'
            elif val_lower in ['negative', 'neg']:
                return 'Negative'
            elif val_lower in ['neutral', 'neut']:
                return 'Neutral'
            elif val_lower in ['', 'nan', 'none']:
                return 'Neutral'
            else:
                # Keep original if it's already properly capitalized
                if val in ['Positive', 'Negative', 'Neutral']:
                    return val
                return 'Neutral'
        
        df["Sentiment"] = df["Sentiment"].apply(normalize_sentiment)
        
        print(f"Normalized Sentiment counts:")
        print(df["Sentiment"].value_counts())
        print(f"{'='*70}\n")
        
        # Normalize Feedback
        df["Feedback"] = df["Feedback"].astype(str).str.strip().str.lower()
        df["Feedback"] = df["Feedback"].replace({
            "": "pending",
            "nan": "pending",
            "none": "pending"
        })
        
        print(f"✅ Data cleaning completed. Shape: {df.shape}")
        return df
        
    except Exception as e:
        print(f"❌ Error loading ticket data: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()


def calculate_metrics(df: pd.DataFrame):
    """Calculate dashboard metrics"""
    if df.empty:
        return {
            "total_tickets": 0,
            "open_tickets": 0,
            "resolved_tickets": 0,
            "pending_tickets": 0,
            "avg_resolution_time": "N/A",
            "satisfaction_rate": 0.0,
        }
    
    total = len(df)
    open_count = len(df[df["ticket_status"] == "Open"])
    resolved_count = len(df[df["ticket_status"] == "Resolved"])
    pending_count = len(df[df["ticket_status"] == "Pending"])
    
    # Satisfaction rate
    feedback_data = df[df["Feedback"].isin(["helpful", "not helpful"])]
    satisfaction_rate = 0.0
    if len(feedback_data) > 0:
        helpful_count = len(feedback_data[feedback_data["Feedback"] == "helpful"])
        satisfaction_rate = (helpful_count / len(feedback_data)) * 100
    
    # Average resolution time
    resolved_df = df[df["ticket_status"] == "Resolved"].copy()
    if not resolved_df.empty and "Ticket Timestamp" in resolved_df.columns:
        resolved_df = resolved_df[resolved_df["Ticket Timestamp"].notna()]
        if not resolved_df.empty:
            now = pd.Timestamp.now()
            resolved_df["resolution_time"] = (now - resolved_df["Ticket Timestamp"]).dt.total_seconds() / 3600
            avg_resolution_time = f"{resolved_df['resolution_time'].mean():.1f} hours"
        else:
            avg_resolution_time = "N/A"
    else:
        avg_resolution_time = "N/A"
    
    return {
        "total_tickets": total,
        "open_tickets": open_count,
        "resolved_tickets": resolved_count,
        "pending_tickets": pending_count,
        "avg_resolution_time": avg_resolution_time,
        "satisfaction_rate": satisfaction_rate,
    }

# Load data
with st.spinner("Loading ticket data..."):
    df = load_ticket_data()
    metrics = calculate_metrics(df)

# Key Performance Metrics
st.markdown("<h2>📊 Key Performance Metrics</h2>", unsafe_allow_html=True)
col1, col2, col3, col4 = st.columns(4)

cols = [col1, col2, col3, col4]
metrics_labels = ["Total Tickets", "Open Tickets", "Resolved Tickets", "Pending Tickets"]
metrics_values = [metrics["total_tickets"], metrics["open_tickets"], metrics["resolved_tickets"], metrics["pending_tickets"]]
metrics_colors = ["#667eea", "#f59e0b", "#10b981", "#6b7280"]

for i in range(4):
    with cols[i]:
        st.markdown(f"""
        <div class="metric-card">
            <div style="font-size: 0.9rem; color: #64748b; font-weight: 600; text-transform: uppercase;">
                {metrics_labels[i]}
            </div>
            <div style="font-size: 2.5rem; font-weight: 700; color: {metrics_colors[i]}; margin-top: 0.5rem;">
                {metrics_values[i]}
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

col5, col6 = st.columns(2)
with col5:
    st.markdown(f"""
    <div class="metric-card">
        <div style="font-size: 0.9rem; color: #64748b;">Avg Resolution Time</div>
        <div style="font-size: 2rem; font-weight: 700; color: #667eea;">{metrics["avg_resolution_time"]}</div>
    </div>
    """, unsafe_allow_html=True)

with col6:
    st.markdown(f"""
    <div class="metric-card">
        <div style="font-size: 0.9rem; color: #64748b;">Satisfaction Rate</div>
        <div style="font-size: 2rem; font-weight: 700; color: #10b981;">{metrics["satisfaction_rate"]:.1f}%</div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# Data Visualizations
if not df.empty:
    st.markdown("<h2>📈 Data Visualizations</h2>", unsafe_allow_html=True)
    
    chart_col1, chart_col2 = st.columns(2)
    
    # Ticket Status
    with chart_col1:
        st.markdown("<h3>Ticket Status Distribution</h3>", unsafe_allow_html=True)
        status_counts = df["ticket_status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Count"]
        fig_status = px.pie(status_counts, values="Count", names="Status",
                           color="Status",
                           color_discrete_map={"Open": "#f59e0b", "Resolved": "#10b981", "Pending": "#6b7280"},
                           hole=0.5)
        fig_status.update_traces(textinfo='percent+label')
        st.plotly_chart(fig_status, use_container_width=True)
    
    # Category Distribution
    with chart_col2:
        st.markdown("<h3>Category Distribution</h3>", unsafe_allow_html=True)
        category_counts = df["ticket_category"].value_counts().reset_index()
        category_counts.columns = ["Category", "Count"]
        fig_category = px.bar(category_counts, x="Category", y="Count",
                             color="Count", color_continuous_scale="Viridis")
        st.plotly_chart(fig_category, use_container_width=True)
    
    st.divider()
    
    chart_col3, chart_col4 = st.columns(2)
    
    # Feedback Distribution
    with chart_col3:
        st.markdown("<h3>Feedback Distribution</h3>", unsafe_allow_html=True)
        feedback_data = df[df["Feedback"].isin(["helpful", "not helpful"])]
        if not feedback_data.empty:
            feedback_counts = feedback_data["Feedback"].value_counts().reset_index()
            feedback_counts.columns = ["Feedback", "Count"]
            fig_feedback = px.pie(feedback_counts, values="Count", names="Feedback",
                                 color="Feedback",
                                 color_discrete_map={"helpful": "#10b981", "not helpful": "#ef4444"})
            st.plotly_chart(fig_feedback, use_container_width=True)
        else:
            st.info("No feedback data available yet")
    
    # ✅ FIXED: Sentiment Analysis with proper normalization
    with chart_col4:
        st.markdown("<h3>Sentiment Analysis</h3>", unsafe_allow_html=True)
        
        if "Sentiment" not in df.columns:
            st.warning("⚠️ No sentiment column found in data")
        else:
            # Get sentiment counts (already normalized in load_ticket_data)
            sentiment_counts = df["Sentiment"].value_counts()
            
            # Debug info
            st.caption(f"Total tickets: {len(df)} | Sentiment entries: {sentiment_counts.sum()}")
            
            # Ensure all three sentiments are present
            sentiment_df = pd.DataFrame({
                'Sentiment': ['Positive', 'Neutral', 'Negative'],
                'Count': [
                    sentiment_counts.get('Positive', 0),
                    sentiment_counts.get('Neutral', 0),
                    sentiment_counts.get('Negative', 0)
                ]
            })
            
            # Only show chart if we have data
            if sentiment_df['Count'].sum() > 0:
                fig_sentiment = px.bar(
                    sentiment_df,
                    x="Sentiment",
                    y="Count",
                    color="Sentiment",
                    color_discrete_map={
                        "Positive": "#10b981",
                        "Neutral": "#3b82f6",
                        "Negative": "#ef4444"
                    },
                    text="Count"
                )
                fig_sentiment.update_traces(textposition='outside')
                fig_sentiment.update_layout(showlegend=False)
                st.plotly_chart(fig_sentiment, use_container_width=True)
                
                # Show breakdown
                with st.expander("📊 Sentiment Breakdown"):
                    for _, row in sentiment_df.iterrows():
                        sentiment = row['Sentiment']
                        count = row['Count']
                        percentage = (count / sentiment_df['Count'].sum() * 100) if sentiment_df['Count'].sum() > 0 else 0
                        st.write(f"**{sentiment}**: {count} ({percentage:.1f}%)")
            else:
                st.warning("⚠️ No sentiment data found. Tickets may not have sentiment scores yet.")
    
    st.divider()
    
    # Ticket Timeline
    st.markdown("<h3>📅 Ticket Timeline</h3>", unsafe_allow_html=True)

    if not df.empty and "Ticket Timestamp" in df.columns:
        timeline_df = df[df["Ticket Timestamp"].notna()].copy()
        
        if not timeline_df.empty:
            timeline_df["Date"] = timeline_df["Ticket Timestamp"].dt.date
            daily_counts = timeline_df.groupby("Date").size().reset_index()
            daily_counts.columns = ["Date", "Tickets"]
            daily_counts["Date"] = pd.to_datetime(daily_counts["Date"])
            
            fig_timeline = px.area(
                daily_counts, 
                x="Date", 
                y="Tickets",
                color_discrete_sequence=["#667eea"],
                title="Daily Ticket Volume"
            )
            fig_timeline.update_layout(
                xaxis_title="Date",
                yaxis_title="Number of Tickets",
                hovermode='x unified'
            )
            st.plotly_chart(fig_timeline, use_container_width=True)
            
            col_t1, col_t2, col_t3 = st.columns(3)
            with col_t1:
                st.metric("Total Days", len(daily_counts))
            with col_t2:
                st.metric("Avg Tickets/Day", f"{daily_counts['Tickets'].mean():.1f}")
            with col_t3:
                st.metric("Peak Day", daily_counts["Tickets"].max())
        else:
            st.warning("⚠️ No valid timestamps found")
    else:
        st.error("❌ Timestamp column missing")
    
    # Recent Tickets
    st.markdown("<h3>🎫 Recent Tickets</h3>", unsafe_allow_html=True)

    if not df.empty and "Ticket Timestamp" in df.columns:
        recent_df = df[df["Ticket Timestamp"].notna()].copy()
        
        if not recent_df.empty:
            recent_df = recent_df.sort_values(by="Ticket Timestamp", ascending=False).head(10)
            recent_df["Ticket Timestamp"] = recent_df["Ticket Timestamp"].dt.strftime("%Y-%m-%d %H:%M")
            
            display_cols = [
                "ticket_id", 
                "ticket_by", 
                "ticket_category", 
                "ticket_status", 
                "Ticket Timestamp",
                "Sentiment", 
                "Feedback"
            ]
            
            display_cols = [col for col in display_cols if col in recent_df.columns]
            
            st.dataframe(
                recent_df[display_cols],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "ticket_id": st.column_config.TextColumn("Ticket ID", width="medium"),
                    "ticket_by": st.column_config.TextColumn("User", width="medium"),
                    "ticket_category": st.column_config.TextColumn("Category", width="small"),
                    "ticket_status": st.column_config.TextColumn("Status", width="small"),
                    "Ticket Timestamp": st.column_config.TextColumn("Created", width="medium"),
                    "Sentiment": st.column_config.TextColumn("Sentiment", width="small"),
                    "Feedback": st.column_config.TextColumn("Feedback", width="small"),
                }
            )
        else:
            st.info("No tickets with valid timestamps")
    else:
        st.warning("No data available")

# Active Alerts
if RAG_AVAILABLE:
    st.divider()
    st.markdown("<h2>🚨 Active Alerts</h2>", unsafe_allow_html=True)
    try:
        active_notifications = notification_system.get_active_notifications()
        if active_notifications:
            for notif in active_notifications:
                priority = notif.get("priority", "medium")
                message = notif.get("message", "No message")
                notif_type = notif.get("type", "general")
                timestamp = notif.get("timestamp", "")
                
                alert_class = "alert-card-high" if priority == "high" else "alert-card"
                
                st.markdown(f"""
                <div class="{alert_class}">
                    <strong>{notif_type.replace('_', ' ').title()}</strong><br>
                    {message}<br>
                    <small style="color: #6b7280;">⏰ {timestamp}</small>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("✅ No active alerts. System is running smoothly!")
    except Exception as e:
        st.error(f"Error loading alerts: {e}")

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: #6b7280; padding: 2rem;">
    <p>🚀 <strong>AI-Powered Smart Support Dashboard</strong></p>
    <p>Built with Streamlit • Powered by RAG & LangChain</p>
</div>
""", unsafe_allow_html=True)