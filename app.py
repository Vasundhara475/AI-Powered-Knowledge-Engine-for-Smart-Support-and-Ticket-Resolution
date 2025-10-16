# app.py — Main application entry point with corrected paths
import sys
import os
import re
import streamlit as st
import pandas as pd
from datetime import datetime

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Enhanced page config with branding
st.set_page_config(
    page_title="🎫 Smart Support Desk",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .subtitle {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .feature-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 1rem;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .stat-card {
        background: white;
        padding: 1.5rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        text-align: center;
    }
    .stat-value {
        font-size: 2.5rem;
        font-weight: bold;
        color: #667eea;
    }
    .stat-label {
        color: #666;
        font-size: 1rem;
        margin-top: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "email" not in st.session_state:
    st.session_state.email = ""
if "is_authed" not in st.session_state:
    st.session_state.is_authed = False
if "user_role" not in st.session_state:
    st.session_state.user_role = "user"

# Ensure user_email is set
if ("user_email" not in st.session_state) or (st.session_state.get("user_email") in ("", "user@example.com")):
    if st.session_state.get("email"):
        st.session_state.user_email = st.session_state.email

# Main header
st.markdown('<h1 class="main-header">🎫 AI-Powered-Knowledge-Engine-for-Smart-Support-and-Ticket-Resolution</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-Powered Customer Support System</p>', unsafe_allow_html=True)

def validate_email(email: str) -> bool:
    """Validate email format"""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))

def login_section():
    """Display login/signup section"""
    st.markdown("### 🔐 Sign In")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        with st.form("login_form", clear_on_submit=False):
            email_input = st.text_input(
                "Email Address",
                placeholder="your.email@example.com",
                key="email_input"
            )
            
            submitted = st.form_submit_button("Sign In", use_container_width=True)
            
            if submitted:
                if not email_input:
                    st.error("Please enter your email address")
                elif not validate_email(email_input):
                    st.error("Please enter a valid email address")
                else:
                    st.session_state.email = email_input.strip().lower()
                    st.session_state.user_email = email_input.strip().lower()
                    st.session_state.is_authed = True
                    st.success(f"✅ Signed in as {email_input}")
                    st.rerun()
        
        st.info("💡 Enter your email to access the support system")

def main_dashboard():
    """Display main dashboard after login"""
    
    # Sidebar Navigation
    with st.sidebar:
        st.header("🧭 Navigation")
        
        # User info
        st.markdown("### 👤 Signed in as:")
        st.code(st.session_state.email)
        
        st.divider()
        
        # Quick stats
        st.markdown("### 📈 Quick Stats")
        try:
            from rag import connect_google_sheet
            sheet = connect_google_sheet("Ticket")
            if sheet:
                records = sheet.get_all_records()
                total_tickets = len(records)
                
                user_tickets = [r for r in records if str(r.get("ticket_by", "")).strip().lower() == st.session_state.email]
                
                st.metric("Your Tickets", len(user_tickets))
                st.metric("Total Tickets", total_tickets)
                
                open_count = len([r for r in user_tickets if r.get("ticket_status") == "Open"])
                resolved_count = len([r for r in user_tickets if r.get("ticket_status") == "Resolved"])
                pending_count = len([r for r in user_tickets if r.get("ticket_status") == "Pending"])
                
                st.caption(f"🟢 Open: {open_count}")
                st.caption(f"✅ Resolved: {resolved_count}")
                st.caption(f"⏸️ Pending: {pending_count}")
        except Exception as e:
            st.warning(f"Could not load stats: {e}")
        
        
            if st.button("💬 Chat", use_container_width=True):
                st.switch_page("pages/chat.py")
            if st.button("📋 My Tickets", use_container_width=True):
                st.switch_page("pages/tickets.py")
            if st.button("📊 Analytics", use_container_width=True):
                st.switch_page("pages/dashboard.py")
            

        st.divider()
        
        # Logout button
        if st.button("🚪 Sign Out", use_container_width=True):
            st.session_state.email = ""
            st.session_state.user_email = ""
            st.session_state.is_authed = False
            st.session_state.user_role = "user"
            st.success("Signed out successfully")
            st.rerun()
    
    # Main content
    show_home_page()

def show_home_page():
    """Display home page with overview"""
    
    st.markdown(f"""
    ## Welcome, {st.session_state.email.split('@')[0].title()}! 👋
    
    Your AI-powered support system is ready to help you with:
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>💬 Intelligent Chat Support</h3>
            <p>Get instant answers powered by RAG technology, knowledge base search, and web integration</p>
            <ul>
                <li>Real-time responses</li>
                <li>Ticket history search</li>
                <li>Smart article recommendations</li>
                <li>Multi-source information gathering</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-card">
            <h3>📊 Analytics Dashboard</h3>
            <p>Comprehensive insights into support operations</p>
            <ul>
                <li>Ticket status tracking</li>
                <li>Category distribution</li>
                <li>Performance metrics</li>
                <li>Coverage reports</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>🎯 Smart Recommendations</h3>
            <p>AI-driven insights for better support</p>
            <ul>
                <li>Article recommendations</li>
                <li>Trend analysis</li>
                <li>User behavior insights</li>
                <li>Proactive suggestions</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="feature-card">
            <h3>🔔 Proactive Alerts</h3>
            <p>Stay informed with intelligent notifications</p>
            <ul>
                <li>Low coverage warnings</li>
                <li>Email alerts</li>
                <li>Confidence monitoring</li>
                <li>System health checks</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.divider()
    
    # Recent activity
    st.markdown("## 📋 Your Recent Activity")
    
    try:
        from rag import connect_google_sheet
        sheet = connect_google_sheet("Ticket")
        if sheet:
            records = sheet.get_all_records()
            
            user_tickets = [r for r in records if str(r.get("ticket_by", "")).strip().lower() == st.session_state.email]
            
            if user_tickets:
                user_tickets.sort(key=lambda x: x.get("ticket_timestamp", ""), reverse=True)
                
                for ticket in user_tickets[:5]:
                    with st.expander(f"🎫 {ticket.get('ticket_id', 'N/A')} - {ticket.get('ticket_category', 'N/A')}"):
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.markdown(f"**Status:** {ticket.get('ticket_status', 'N/A')}")
                        with col2:
                            st.markdown(f"**Category:** {ticket.get('ticket_category', 'N/A')}")
                        with col3:
                            st.markdown(f"**Feedback:** {ticket.get('Feedback', 'N/A')}")
                        
                        st.markdown(f"**Content:** {ticket.get('ticket_content', 'N/A')[:200]}...")
                        st.caption(f"Created: {ticket.get('ticket_timestamp', 'N/A')}")
            else:
                st.info("No tickets found. Start a chat to create your first ticket!")
    except Exception as e:
        st.error(f"Could not load recent activity: {e}")

# Main flow
if not st.session_state.is_authed:
    login_section()
else:
    main_dashboard()

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem 0;">
    <p>🎫 Smart Support Desk v2.0 | Powered by AI & RAG Technology</p>
    <p>© 2025 All Rights Reserved</p>
</div>
""", unsafe_allow_html=True)
