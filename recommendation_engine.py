# recommendation_engine.py — Enhanced Recommendation Engine (Place in myenv/ folder)
import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import streamlit as st
import plotly.express as px

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import from rag
try:
    from rag import connect_google_sheet
except Exception as e:
    st.error(f"Error importing rag module: {e}")
    st.stop()

def normalize_feedback(feedback_value: str) -> str:
    """Normalize feedback to only 'helpful' or 'not helpful'"""
    if not feedback_value or str(feedback_value).strip() == "":
        return ""
    feedback_lower = str(feedback_value).lower().strip()
    
    if feedback_lower in ['helpful', 'positive', 'good', 'thumbs_up', 'yes', '5', '4', 'satisfied']:
        return "helpful"
    elif feedback_lower in ['not helpful', 'negative', 'bad', 'thumbs_down', 'no', '1', '2', 'unsatisfied']:
        return "not helpful"
    else:
        return ""

def load_ticket_data_strict():
    """Load ticket data with STRICT column validation - READ VALUES AS-IS"""
    try:
        sheet = connect_google_sheet("Ticket")
        if not sheet:
            return pd.DataFrame()
        
        records = sheet.get_all_records()
        if not records:
            return pd.DataFrame()
        
        df = pd.DataFrame(records)
        
        required_columns = [
            "ticket_id", "ticket_by", "ticket_category", "ticket_content",
            "ticket_status", "ticket_timestamp", "suggested_article",
            "Feedback", "sentiment"
        ]
        
        for col in required_columns:
            if col not in df.columns:
                df[col] = ""
        
        # READ FEEDBACK AS-IS FROM SHEET (no normalization during analysis)
        df["Feedback"] = df["Feedback"].astype(str).str.strip()
        
        # READ SENTIMENT AS-IS FROM SHEET (no recalculation)
        df["sentiment"] = df["sentiment"].astype(str).str.strip()
        df["sentiment"] = df["sentiment"].replace("", "Neutral")
        
        df["ticket_timestamp"] = pd.to_datetime(df["ticket_timestamp"], errors="coerce")
        df["ticket_status"] = df["ticket_status"].fillna("Open").astype(str)
        df["ticket_category"] = df["ticket_category"].fillna("Other").astype(str)
        
        return df
    except Exception as e:
        st.error(f"Error loading ticket data: {e}")
        return pd.DataFrame()

def get_category_recommendations(df: pd.DataFrame, top_n: int = 5) -> List[Dict]:
    """Get recommendations based on category analysis - USE SHEET VALUES"""
    if df.empty:
        return []
    
    try:
        category_counts = df["ticket_category"].value_counts().to_dict()
        recommendations = []
        
        for category, count in category_counts.items():
            if count < 3:
                continue
            
            category_df = df[df["ticket_category"] == category]
            total = len(category_df)
            resolved = len(category_df[category_df["ticket_status"] == "Resolved"])
            resolution_rate = (resolved / total * 100) if total > 0 else 0
            
            # USE EXACT FEEDBACK VALUES FROM SHEET
            feedback_df = category_df[category_df["Feedback"].isin(["helpful", "not helpful"])]
            
            if len(feedback_df) > 0:
                helpful = len(feedback_df[feedback_df["Feedback"] == "helpful"])
                satisfaction_rate = (helpful / len(feedback_df) * 100)
            else:
                satisfaction_rate = 0.0
            
            issues = []
            if resolution_rate < 50:
                issues.append(f"Low resolution rate ({resolution_rate:.1f}%)")
            if satisfaction_rate < 60:
                issues.append(f"Low satisfaction ({satisfaction_rate:.1f}%)")
            
            if issues:
                recommendations.append({
                    "category": category,
                    "ticket_count": count,
                    "resolution_rate": resolution_rate,
                    "satisfaction_rate": satisfaction_rate,
                    "issues": ", ".join(issues),
                    "priority": "High" if resolution_rate < 30 or satisfaction_rate < 40 else "Medium"
                })
        
        recommendations.sort(key=lambda x: (x["priority"] == "High", x["ticket_count"]), reverse=True)
        return recommendations[:top_n]
    
    except Exception as e:
        st.error(f"Error generating category recommendations: {e}")
        return []


def get_article_recommendations(df: pd.DataFrame, top_n: int = 10) -> List[Dict]:
    """Get article recommendations - USE SHEET FEEDBACK VALUES"""
    if df.empty:
        return []
    
    try:
        article_data = df[df["suggested_article"].notna() & (df["suggested_article"] != "")].copy()
        
        if article_data.empty:
            return []
        
        article_stats = []
        
        for article in article_data["suggested_article"].unique():
            article_df = article_data[article_data["suggested_article"] == article]
            total_uses = len(article_df)
            
            # USE EXACT FEEDBACK VALUES FROM SHEET
            feedback_df = article_df[article_df["Feedback"].isin(["helpful", "not helpful"])]
            
            if len(feedback_df) > 0:
                helpful = len(feedback_df[feedback_df["Feedback"] == "helpful"])
                effectiveness = (helpful / len(feedback_df) * 100)
            else:
                effectiveness = 0.0
            
            categories = article_df["ticket_category"].value_counts().to_dict()
            primary_category = max(categories, key=categories.get) if categories else "Unknown"
            
            article_stats.append({
                "article": article,
                "uses": total_uses,
                "effectiveness": effectiveness,
                "primary_category": primary_category,
                "recommendation": "Expand" if effectiveness > 70 else ("Revise" if effectiveness < 40 else "Maintain")
            })
        
        article_stats.sort(key=lambda x: x["effectiveness"], reverse=True)
        return article_stats[:top_n]
    
    except Exception as e:
        st.error(f"Error generating article recommendations: {e}")
        return []

def get_user_behavior_insights(df: pd.DataFrame) -> Dict:
    """Get insights about user behavior patterns"""
    if df.empty:
        return {}
    
    try:
        insights = {}
        
        if "ticket_timestamp" in df.columns:
            time_df = df[df["ticket_timestamp"].notna()].copy()
            if not time_df.empty:
                time_df["hour"] = time_df["ticket_timestamp"].dt.hour
                hour_counts = time_df["hour"].value_counts().sort_index()
                peak_hour = hour_counts.idxmax()
                insights["peak_hour"] = f"{peak_hour}:00 - {peak_hour+1}:00"
                insights["peak_hour_count"] = int(hour_counts.max())
        
        user_counts = df["ticket_by"].value_counts()
        if not user_counts.empty:
            insights["most_active_user"] = user_counts.index[0]
            insights["most_active_user_tickets"] = int(user_counts.iloc[0])
        
        unique_users = df["ticket_by"].nunique()
        if unique_users > 0:
            insights["avg_tickets_per_user"] = len(df) / unique_users
        
        problematic_categories = []
        for category in df["ticket_category"].unique():
            cat_df = df[df["ticket_category"] == category]
            feedback_df = cat_df[cat_df["Feedback"].isin(["helpful", "not helpful"])]
            if len(feedback_df) >= 3:
                not_helpful = len(feedback_df[feedback_df["Feedback"] == "not helpful"])
                not_helpful_rate = (not_helpful / len(feedback_df) * 100)
                if not_helpful_rate > 30:
                    problematic_categories.append({
                        "category": category,
                        "not_helpful_rate": not_helpful_rate
                    })
        
        if problematic_categories:
            problematic_categories.sort(key=lambda x: x["not_helpful_rate"], reverse=True)
            insights["problematic_category"] = problematic_categories[0]["category"]
            insights["problematic_rate"] = problematic_categories[0]["not_helpful_rate"]
        
        return insights
    
    except Exception as e:
        st.error(f"Error generating user insights: {e}")
        return {}

def get_trend_analysis(df: pd.DataFrame, days: int = 7) -> Dict:
    """Analyze trends - USE SHEET VALUES"""
    if df.empty or "ticket_timestamp" not in df.columns:
        return {}
    
    try:
        cutoff_date = datetime.now() - timedelta(days=days)
        recent_df = df[df["ticket_timestamp"] >= cutoff_date].copy()
        
        if recent_df.empty:
            return {"message": f"No tickets in the last {days} days"}
        
        trends = {}
        trends["total_tickets"] = len(recent_df)
        trends["daily_avg"] = len(recent_df) / days
        
        status_dist = recent_df["ticket_status"].value_counts().to_dict()
        trends["status_distribution"] = status_dist
        
        category_dist = recent_df["ticket_category"].value_counts().to_dict()
        trends["top_categories"] = dict(list(category_dist.items())[:3])
        
        # USE SENTIMENT VALUES FROM SHEET
        sentiment_dist = recent_df["sentiment"].value_counts().to_dict()
        trends["sentiment_distribution"] = sentiment_dist
        
        # USE FEEDBACK VALUES FROM SHEET
        feedback_df = recent_df[recent_df["Feedback"].isin(["helpful", "not helpful"])]
        
        if len(feedback_df) > 0:
            helpful = len(feedback_df[feedback_df["Feedback"] == "helpful"])
            trends["satisfaction_rate"] = (helpful / len(feedback_df) * 100)
        else:
            trends["satisfaction_rate"] = 0.0
        
        return trends
    
    except Exception as e:
        st.error(f"Error analyzing trends: {e}")
        return {}

# Streamlit UI
st.set_page_config(
    page_title="Recommendation Engine",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 AI-Powered Recommendation Engine")
st.caption("Smart insights and recommendations for improving support operations")

# Load data
with st.spinner("Loading ticket data..."):
    df = load_ticket_data_strict()

if df.empty:
    st.warning("No ticket data available. Start chatting to generate recommendations!")
    st.stop()

if st.button("🔄 Refresh Data"):
    st.rerun()

st.divider()

# Category Recommendations
st.header("📂 Category Recommendations")
st.caption("Categories that need attention based on resolution and satisfaction rates")

category_recs = get_category_recommendations(df, top_n=5)

if category_recs:
    for rec in category_recs:
        priority_color = "🔴" if rec["priority"] == "High" else "🟡"
        
        with st.expander(f"{priority_color} {rec['category']} ({rec['ticket_count']} tickets)"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Resolution Rate", f"{rec['resolution_rate']:.1f}%")
            with col2:
                st.metric("Satisfaction Rate", f"{rec['satisfaction_rate']:.1f}%")
            with col3:
                st.markdown(f"**Priority:** {rec['priority']}")
            
            st.markdown(f"**Issues:** {rec['issues']}")
            
            st.markdown("**Recommended Actions:**")
            if rec['resolution_rate'] < 50:
                st.markdown("- ✅ Add more knowledge base articles for this category")
                st.markdown("- ✅ Review and update existing documentation")
            if rec['satisfaction_rate'] < 60:
                st.markdown("- ✅ Analyze user feedback for common pain points")
                st.markdown("- ✅ Improve article quality and relevance")
else:
    st.success("✅ All categories performing well!")

st.divider()

# Article Performance
st.header("📄 Article Performance Analysis")
st.caption("Recommended articles and their effectiveness")

article_recs = get_article_recommendations(df, top_n=10)

if article_recs:
    article_df = pd.DataFrame(article_recs)
    
    st.dataframe(
        article_df,
        column_config={
            "article": st.column_config.TextColumn("Article Title", width="large"),
            "uses": st.column_config.NumberColumn("Times Used", width="small"),
            "effectiveness": st.column_config.ProgressColumn("Effectiveness", width="medium", format="%.1f%%", min_value=0, max_value=100),
            "primary_category": st.column_config.TextColumn("Primary Category", width="medium"),
            "recommendation": st.column_config.TextColumn("Action", width="small")
        },
        hide_index=True,
        use_container_width=True
    )
    
    fig = px.scatter(
        article_df,
        x="uses",
        y="effectiveness",
        color="recommendation",
        size="uses",
        hover_data=["article", "primary_category"],
        title="Article Performance Matrix",
        labels={"uses": "Usage Count", "effectiveness": "Effectiveness (%)"},
        color_discrete_map={"Expand": "#28a745", "Maintain": "#ffc107", "Revise": "#dc3545"}
    )
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No article data available for analysis")

st.divider()

# User Behavior Insights
st.header("👥 User Behavior Insights")
st.caption("Understanding user patterns and preferences")

insights = get_user_behavior_insights(df)

if insights:
    col1, col2 = st.columns(2)
    
    with col1:
        if "peak_hour" in insights:
            st.metric("Peak Activity Hour", insights["peak_hour"], 
                     delta=f"{insights['peak_hour_count']} tickets")
        
        if "most_active_user" in insights:
            st.metric("Most Active User", insights["most_active_user"],
                     delta=f"{insights['most_active_user_tickets']} tickets")
    
    with col2:
        if "avg_tickets_per_user" in insights:
            st.metric("Avg Tickets per User", f"{insights['avg_tickets_per_user']:.1f}")
        
        if "problematic_category" in insights:
            st.metric("Most Problematic Category", insights["problematic_category"],
                     delta=f"{insights['problematic_rate']:.1f}% not helpful",
                     delta_color="inverse")
else:
    st.info("Insufficient data for user behavior analysis")

st.divider()

# Trend Analysis
st.header("📈 Trend Analysis")

period = st.selectbox("Select Period", [7, 14, 30], format_func=lambda x: f"Last {x} days")

trends = get_trend_analysis(df, days=period)

if trends and "message" not in trends:
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Tickets", trends["total_tickets"])
    with col2:
        st.metric("Daily Average", f"{trends['daily_avg']:.1f}")
    with col3:
        st.metric("Satisfaction Rate", f"{trends['satisfaction_rate']:.1f}%")
    
    if "status_distribution" in trends:
        st.subheader("Status Distribution")
        status_df = pd.DataFrame(list(trends["status_distribution"].items()), 
                                columns=["Status", "Count"])
        fig_status = px.pie(status_df, values="Count", names="Status", hole=0.4)
        st.plotly_chart(fig_status, use_container_width=True)
    
    if "top_categories" in trends:
        st.subheader("Top Categories")
        cat_df = pd.DataFrame(list(trends["top_categories"].items()),
                             columns=["Category", "Count"])
        fig_cat = px.bar(cat_df, x="Category", y="Count", color="Count")
        st.plotly_chart(fig_cat, use_container_width=True)
elif trends and "message" in trends:
    st.info(trends["message"])
else:
    st.warning("Unable to analyze trends")

st.divider()

# Export Recommendations
st.header("📥 Export Recommendations")

if st.button("Generate Recommendation Report"):
    report = f"""
SMART SUPPORT DESK - RECOMMENDATION REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

========================================
CATEGORY RECOMMENDATIONS
========================================

"""
    for rec in category_recs:
        report += f"""
Category: {rec['category']}
- Tickets: {rec['ticket_count']}
- Resolution Rate: {rec['resolution_rate']:.1f}%
- Satisfaction Rate: {rec['satisfaction_rate']:.1f}%
- Priority: {rec['priority']}
- Issues: {rec['issues']}

"""
    
    report += """
========================================
ARTICLE PERFORMANCE
========================================

"""
    for article in article_recs[:5]:
        report += f"""
Article: {article['article']}
- Uses: {article['uses']}
- Effectiveness: {article['effectiveness']:.1f}%
- Category: {article['primary_category']}
- Recommendation: {article['recommendation']}

"""
    
    st.download_button(
        label="Download Report",
        data=report,
        file_name=f"recommendations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
        mime="text/plain"
    )

st.divider()

st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem 0;">
    <p>🎯 AI-Powered Recommendation Engine | Smart Support Desk v2.0</p>
</div>
""", unsafe_allow_html=True)
