# tickets.py — Enhanced with Advanced Filtering

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta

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


# Page config
st.set_page_config(page_title="📋 Ticket Management", page_icon="📋", layout="wide")

# Custom CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .ticket-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        border-left: 4px solid #667eea;
    }
    
    .status-badge {
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .status-open {
        background: #dbeafe;
        color: #1e40af;
    }
    
    .status-resolved {
        background: #d1fae5;
        color: #065f46;
    }
    
    .status-pending {
        background: #fed7aa;
        color: #92400e;
    }
    
    .filter-section {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Auth check
if not st.session_state.get("is_authed") and not st.session_state.get("user_email"):
    st.warning("⚠️ Please login first")
    st.page_link("app.py", label="🏠 Go to Login")
    st.stop()

# Import backend functions
try:
    from rag import (
        connect_google_sheet,
        update_ticket_cells,
        update_ticket_status,
        query_tickets_from_sheet,
        detect_sentiment,
    )
    RAG_AVAILABLE = True
except ImportError as e:
    RAG_AVAILABLE = False
    rag_error = str(e)

st.title("📋 My Tickets")

# Get user email
user_email = st.session_state.get("user_email") or st.session_state.get("email", "Unknown")
st.markdown(f"**User:** {user_email}")

if not RAG_AVAILABLE:
    st.error(f"🚫 Ticketing System Not Available\n\nError: {rag_error}")
    st.stop()

# Load tickets
@st.cache_data(ttl=30)
def load_tickets():
    """Load tickets from Google Sheets"""
    try:
        sheet = connect_google_sheet("Ticket")
        if not sheet:
            return pd.DataFrame()
        
        records = sheet.get_all_records()
        if not records:
            return pd.DataFrame()
        
        df = pd.DataFrame(records)
        
        expected_cols = [
            "ticket_id", "ticket_by", "ticket_category", "ticket_content",
            "ticket_status", "Ticket_Timestamp", "Suggested_Article", "Feedback", "Sentiment"
        ]
        
        for col in expected_cols:
            if col not in df.columns:
                df[col] = ""
        
        df["ticket_status"] = df["ticket_status"].fillna("Open").astype(str)
        df["ticket_category"] = df["ticket_category"].fillna("Other").astype(str)
        df["Feedback"] = df["Feedback"].fillna("").astype(str)
        df["Sentiment"] = df["Sentiment"].fillna("Neutral").astype(str)
        df["ticket_by"] = df["ticket_by"].astype(str)
        
        try:
            df["Ticket_Timestamp"] = pd.to_datetime(df["Ticket_Timestamp"], errors="coerce")
        except Exception:
            df["Ticket_Timestamp"] = pd.NaT
        
        return df
    except Exception as e:
        st.error(f"Error loading tickets: {e}")
        return pd.DataFrame()

with st.spinner("🔄 Loading tickets..."):
    all_tickets = load_tickets()

if all_tickets.empty:
    st.info("📭 No tickets found. Start a new chat to create your first ticket!")
    if st.button("💬 Start New Chat"):
        st.switch_page("pages/chat.py")
    st.stop()

# Filter by user
user_email_normalized = user_email.strip().lower()
user_tickets = all_tickets[
    all_tickets["ticket_by"].astype(str).str.strip().str.lower() == user_email_normalized
].copy()

if user_tickets.empty:
    st.info(f"📭 No tickets found for {user_email}")
    if st.button("💬 Start New Chat"):
        st.switch_page("pages/chat.py")
    st.stop()

# ADVANCED FILTERS IN SIDEBAR
st.sidebar.markdown("### 🔍 Advanced Filters")

# Quick date filters
st.sidebar.markdown("**📅 Quick Date Filters**")
quick_filter_col1, quick_filter_col2 = st.sidebar.columns(2)

with quick_filter_col1:
    if st.button("Today", use_container_width=True):
        st.session_state["date_filter"] = "today"
    if st.button("This Week", use_container_width=True):
        st.session_state["date_filter"] = "week"

with quick_filter_col2:
    if st.button("This Month", use_container_width=True):
        st.session_state["date_filter"] = "month"
    if st.button("All Time", use_container_width=True):
        st.session_state["date_filter"] = "all"

# Custom date range
st.sidebar.markdown("**📆 Custom Date Range**")
use_custom_date = st.sidebar.checkbox("Use custom date range")

if use_custom_date:
    min_date = user_tickets["Ticket_Timestamp"].min()
    max_date = user_tickets["Ticket_Timestamp"].max()
    
    if pd.notna(min_date) and pd.notna(max_date):
        date_range = st.sidebar.date_input(
            "Select date range",
            value=(min_date.date(), max_date.date()),
            min_value=min_date.date(),
            max_value=max_date.date()
        )
        if len(date_range) == 2:
            st.session_state["custom_date_start"] = date_range[0]
            st.session_state["custom_date_end"] = date_range[1]

st.sidebar.markdown("---")

# Multi-select filters
st.sidebar.markdown("**📊 Status Filter**")
all_statuses = sorted(user_tickets["ticket_status"].unique().tolist())
selected_statuses = st.sidebar.multiselect(
    "Select status(es)",
    options=all_statuses,
    default=all_statuses,
    key="status_filter"
)

st.sidebar.markdown("**📁 Category Filter**")
all_categories = sorted(user_tickets["ticket_category"].unique().tolist())
selected_categories = st.sidebar.multiselect(
    "Select category(ies)",
    options=all_categories,
    default=all_categories,
    key="category_filter"
)

st.sidebar.markdown("**💬 Feedback Filter**")
feedback_options = ["helpful", "not helpful", "No feedback"]
selected_feedback = st.sidebar.multiselect(
    "Select feedback type(s)",
    options=feedback_options,
    default=feedback_options,
    key="feedback_filter"
)

st.sidebar.markdown("**😊 Sentiment Filter**")
all_sentiments = sorted(user_tickets["Sentiment"].unique().tolist())
selected_sentiments = st.sidebar.multiselect(
    "Select sentiment(s)",
    options=all_sentiments,
    default=all_sentiments,
    key="sentiment_filter"
)

st.sidebar.markdown("---")

# Keyword search
st.sidebar.markdown("**🔍 Search Keywords**")
search_keyword = st.sidebar.text_input(
    "Search in ticket content",
    placeholder="Enter keywords...",
    key="keyword_search"
)

st.sidebar.markdown("---")

# Sort options
st.sidebar.markdown("**↕️ Sort By**")
sort_by = st.sidebar.selectbox(
    "Sort order",
    options=["Newest First", "Oldest First", "Status (A-Z)", "Category (A-Z)"],
    key="sort_option"
)

# Apply filters
filtered_tickets = user_tickets.copy()

# Date filter
date_filter_type = st.session_state.get("date_filter", "all")
if date_filter_type != "all" and pd.notna(filtered_tickets["Ticket_Timestamp"]).any():
    now = datetime.now()
    if date_filter_type == "today":
        filtered_tickets = filtered_tickets[
            filtered_tickets["Ticket_Timestamp"].dt.date == now.date()
        ]
    elif date_filter_type == "week":
        week_ago = now - timedelta(days=7)
        filtered_tickets = filtered_tickets[
            filtered_tickets["Ticket_Timestamp"] >= week_ago
        ]
    elif date_filter_type == "month":
        month_ago = now - timedelta(days=30)
        filtered_tickets = filtered_tickets[
            filtered_tickets["Ticket_Timestamp"] >= month_ago
        ]

# Custom date range filter
if use_custom_date and "custom_date_start" in st.session_state and "custom_date_end" in st.session_state:
    start_date = pd.Timestamp(st.session_state["custom_date_start"])
    end_date = pd.Timestamp(st.session_state["custom_date_end"]) + timedelta(days=1)  # Include end date
    filtered_tickets = filtered_tickets[
        (filtered_tickets["Ticket_Timestamp"] >= start_date) &
        (filtered_tickets["Ticket_Timestamp"] < end_date)
    ]

# Status filter
if selected_statuses:
    filtered_tickets = filtered_tickets[filtered_tickets["ticket_status"].isin(selected_statuses)]

# Category filter
if selected_categories:
    filtered_tickets = filtered_tickets[filtered_tickets["ticket_category"].isin(selected_categories)]

# Feedback filter
if selected_feedback:
    feedback_conditions = []
    if "helpful" in selected_feedback:
        feedback_conditions.append(filtered_tickets["Feedback"] == "helpful")
    if "not helpful" in selected_feedback:
        feedback_conditions.append(filtered_tickets["Feedback"] == "not helpful")
    if "No feedback" in selected_feedback:
        feedback_conditions.append(filtered_tickets["Feedback"] == "")
    
    if feedback_conditions:
        combined_condition = feedback_conditions[0]
        for condition in feedback_conditions[1:]:
            combined_condition = combined_condition | condition
        filtered_tickets = filtered_tickets[combined_condition]

# Sentiment filter
if selected_sentiments:
    filtered_tickets = filtered_tickets[filtered_tickets["Sentiment"].isin(selected_sentiments)]

# Keyword search
if search_keyword and search_keyword.strip():
    keyword_lower = search_keyword.lower().strip()
    filtered_tickets = filtered_tickets[
        filtered_tickets["ticket_content"].astype(str).str.lower().str.contains(keyword_lower, na=False)
    ]

# Sort
if sort_by == "Newest First":
    filtered_tickets = filtered_tickets.sort_values("Ticket_Timestamp", ascending=False)
elif sort_by == "Oldest First":
    filtered_tickets = filtered_tickets.sort_values("Ticket_Timestamp", ascending=True)
elif sort_by == "Status (A-Z)":
    filtered_tickets = filtered_tickets.sort_values("ticket_status")
elif sort_by == "Category (A-Z)":
    filtered_tickets = filtered_tickets.sort_values("ticket_category")

# Display count with filter summary
st.markdown(f"### Showing {len(filtered_tickets)} of {len(user_tickets)} ticket(s)")

# Display active filters
active_filters = []
if date_filter_type != "all":
    active_filters.append(f"📅 {date_filter_type.title()}")
if use_custom_date:
    active_filters.append("📆 Custom Date Range")
if len(selected_statuses) < len(all_statuses):
    active_filters.append(f"📊 {len(selected_statuses)} Status(es)")
if len(selected_categories) < len(all_categories):
    active_filters.append(f"📁 {len(selected_categories)} Category(ies)")
if search_keyword:
    active_filters.append(f"🔍 Keyword: '{search_keyword}'")

if active_filters:
    st.info("**Active Filters:** " + " | ".join(active_filters))

if st.button("🔄 Clear All Filters"):
    st.session_state["date_filter"] = "all"
    st.session_state["status_filter"] = all_statuses
    st.session_state["category_filter"] = all_categories
    st.session_state["feedback_filter"] = feedback_options
    st.session_state["sentiment_filter"] = all_sentiments
    st.session_state["keyword_search"] = ""
    st.cache_data.clear()
    st.rerun()

st.markdown("---")

# Display tickets (keep existing display code)
if filtered_tickets.empty:
    st.info("📭 No tickets match your filter criteria.")
else:
    for idx, ticket in filtered_tickets.iterrows():
        # ... (keep existing ticket display code from previous version) ...
        ticket_id = ticket.get("ticket_id", f"TKT-{idx}")
        category = ticket.get("ticket_category", "Other")
        status = ticket.get("ticket_status", "Open")
        content = ticket.get("ticket_content", "No content")
        timestamp = ticket.get("Ticket_Timestamp", "Unknown date")
        suggested_articles = ticket.get("Suggested_Article", "")
        feedback = ticket.get("Feedback", "")
        sentiment = ticket.get("Sentiment", "Neutral")
        
        if pd.notna(timestamp) and timestamp != "Unknown date":
            try:
                timestamp_str = timestamp.strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                timestamp_str = str(timestamp)
        else:
            timestamp_str = "Unknown date"
        
        if status.lower() in ["closed", "resolved"]:
            status_emoji = "✅"
            status_class = "status-resolved"
        elif status.lower() == "open":
            status_emoji = "🔄"
            status_class = "status-open"
        elif status.lower() == "pending":
            status_emoji = "⏳"
            status_class = "status-pending"
        else:
            status_emoji = "❓"
            status_class = "status-open"
        
        sentiment_map = {"Positive": "😊", "Negative": "😞", "Neutral": "😐"}
        sentiment_emoji = sentiment_map.get(sentiment, "😐")
        
        with st.container():
            col1, col2, col3 = st.columns([3, 1.5, 1.5])
            
            with col1:
                st.markdown(f"### {status_emoji} Ticket #{ticket_id}")
                st.markdown(f"**Category:** {category}")
            
            with col2:
                st.markdown(f"**Status**")
                st.markdown(f"<span class='status-badge {status_class}'>{status}</span>", unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"**Created**")
                st.caption(timestamp_str)
            
            with st.expander("📄 View Full Details", expanded=False):
                detail_col1, detail_col2 = st.columns(2)
                
                with detail_col1:
                    st.markdown(f"**🎫 Ticket ID:** `{ticket_id}`")
                    st.markdown(f"**📁 Category:** {category}")
                    st.markdown(f"**📊 Status:** {status}")
                    st.markdown(f"**{sentiment_emoji} Sentiment:** {sentiment}")
                
                with detail_col2:
                    st.markdown(f"**📅 Created:** {timestamp_str}")
                    if feedback:
                        feedback_emoji = "👍" if feedback == "helpful" else "👎"
                        st.markdown(f"**{feedback_emoji} Feedback:** {feedback}")
                    else:
                        st.markdown(f"**💬 Feedback:** No feedback yet")
                
                st.markdown("---")
                st.markdown("**💬 Full Conversation:**")
                if content and content != "No content":
                    formatted_content = content.replace("User:", "\n**User:**").replace("AI:", "\n**AI:**")
                    st.markdown(formatted_content)
                else:
                    st.info("No conversation content available")
                
                if suggested_articles and suggested_articles.strip():
                    st.markdown("---")
                    st.markdown("**📚 Suggested Articles:**")
                    articles_list = [a.strip() for a in suggested_articles.split(",") if a.strip()]
                    for article in articles_list:
                        st.markdown(f"- {article}")
            
            if status.lower() in ["open", "pending"]:
                action_col1, action_col2, action_col3 = st.columns(3)
                
                with action_col1:
                    if st.button("💬 Continue Chat", key=f"chat_{ticket_id}", use_container_width=True):
                        st.session_state.ticket_id = ticket_id
                        st.session_state.user_email = user_email
                        st.switch_page("pages/chat.py")
                
                with action_col2:
                    if st.button("✅ Mark Resolved", key=f"resolve_{ticket_id}", use_container_width=True):
                        try:
                            sheet = connect_google_sheet("Ticket")
                            if sheet:
                                success = update_ticket_status(sheet, str(ticket_id), "Resolved")
                                if success:
                                    st.success("✅ Ticket marked as resolved!")
                                    st.cache_data.clear()
                                    st.rerun()
                        except Exception as e:
                            st.error(f"Error: {e}")
                
                with action_col3:
                    if st.button("🔄 Reopen", key=f"reopen_{ticket_id}", use_container_width=True):
                        try:
                            sheet = connect_google_sheet("Ticket")
                            if sheet:
                                success = update_ticket_status(sheet, str(ticket_id), "Open")
                                if success:
                                    st.success("🔄 Ticket reopened!")
                                    st.cache_data.clear()
                                    st.rerun()
                        except Exception as e:
                            st.error(f"Error: {e}")
            
            st.markdown("---")

# Summary statistics (keep existing sidebar stats)
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Ticket Summary")

status_counts = user_tickets["ticket_status"].value_counts().to_dict()
for status, count in sorted(status_counts.items()):
    if status.lower() in ["closed", "resolved"]:
        st.sidebar.markdown(f"✅ {status}: **{count}**")
    elif status.lower() == "open":
        st.sidebar.markdown(f"🔄 {status}: **{count}**")
    elif status.lower() == "pending":
        st.sidebar.markdown(f"⏳ {status}: **{count}**")

st.sidebar.markdown(f"**Total Tickets:** {len(user_tickets)}")


st.divider()
st.markdown("<p style='text-align: center; color: gray; font-size: 0.8em;'>"
            "🎫 Smart Support Desk v2.0 | Powered by AI & RAG<br>"
            "© 2025 | Built with Streamlit</p>", 
            unsafe_allow_html=True)
   
