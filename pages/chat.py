from __future__ import annotations

import sys
import os
import uuid
from datetime import datetime, timedelta
import streamlit as st

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Backend imports
try:
    from rag import (
        AdvancedChatbot,
        connect_google_sheet,
        notification_system,
        send_intelligent_alert,
        CONFIDENCE_THRESHOLD,
        update_ticket_cells,
        normalize_feedback_value,
        detect_sentiment,
        append_ticket_row,
        ALERT_EMAIL_FROM,
        ALERT_EMAIL_PASSWORD,
        update_ticket_feedback
    )
except Exception as e:
    st.error(f"Error importing backend: {e}")
    st.stop()

# After imports
if not st.session_state.get("is_authed") and not st.session_state.get("user_email"):
    st.error("⚠️ Please sign in to access this page")
    if st.button("🏠 Back to Login", type="primary"):
        st.switch_page("app.py")
    st.stop()


with st.sidebar:
    st.header("🧭 Navigation")
    st.markdown("### 👤 Signed in as:")
    st.code(st.session_state.email)
    if st.button("💬 Chat", use_container_width=True):
        st.switch_page("pages/chat.py")
    if st.button("📋 My Tickets", use_container_width=True):
        st.switch_page("pages/tickets.py")
    if st.button("📊 Analytics", use_container_width=True):
        st.switch_page("pages/dashboard.py")
    st.divider()


# Sample Queries
SAMPLE_QUERIES = [
    "What material are the Derby Shoes made of?",
    "Is the Pile-Lined Slippers available in stock?",
    "Can I return the Chelsea Boots if they don't fit?",
    "How long will it take for Sneakers to be delivered?",
    "What tickets have I submitted before?",
]

# Page Setup
st.set_page_config(page_title="Smart Support Chat", page_icon="💬", layout="wide")
st.title("💬 Smart Support Desk")
st.caption("Real-time answers with intelligent alerts and automatic satisfaction detection.")

def ensure_session():
    """Ensure session state variables are initialized"""
    defaults = {
        "chatbot": AdvancedChatbot(),
        "chat_history": [],
        "user_email": "",
        "current_category": None,
        "ticket_id": None,
        "session_initialized": False,
        "last_activity": datetime.now(),
        "chat_locked": False,
        "ticket_created_in_sheet": False,
        "suggested_articles": [],
        "active_alerts": [],
        "show_feedback": False,
        "alert_counter": 0,
        "last_feedback": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

ensure_session()

# Require authenticated email
if not st.session_state.get("user_email"):
    st.session_state["user_email"] = st.session_state.get("email", "").strip().lower()
    if not st.session_state["user_email"]:
        st.error("No authenticated email found. Please sign in from the main app.")
        st.stop()

def update_activity():
    st.session_state["last_activity"] = datetime.now()

def connect_ticket_sheet():
    try:
        return connect_google_sheet("Ticket")
    except Exception:
        return None

def start_user_session():
    if st.session_state.get("session_initialized", False):
        return
    
    if not st.session_state["ticket_id"]:
        st.session_state["ticket_id"] = str(uuid.uuid4())
    
    st.session_state["chatbot"].start_user_session(
        user_id=st.session_state["user_email"],
        ticket_id=st.session_state["ticket_id"],
    )
    
    st.session_state["session_initialized"] = True
    update_activity()

def create_ticket_in_sheet():
    """Create initial ticket row when first message is sent"""
    if st.session_state.get("ticket_created_in_sheet", False):
        return
    
    try:
        sheet = connect_ticket_sheet()
        if not sheet:
            return
        
        # Get first user message
        first_message = ""
        for msg in st.session_state["chat_history"]:
            if msg.get("role") == "user":
                first_message = msg.get("content", "")
                break
        
        if not first_message:
            return
        
        # Detect initial sentiment
        sentiment = detect_sentiment(first_message)
        category = st.session_state.get("current_category", "Other")
        
        # Get suggested articles
        suggested_articles = ", ".join(st.session_state.get("suggested_articles", [])[:3])
        
        # Append ticket row
        append_ticket_row(
            sheet=sheet,
            ticket_id=str(st.session_state["ticket_id"]),
            ticket_by=st.session_state["user_email"],
            ticket_category=category,
            ticket_content=first_message[:500] + " [Will be updated with full conversation]",
            ticket_status="Open",
            suggested_article=suggested_articles,
            feedback="",
            sentiment=sentiment,
        )
        
        st.session_state["ticket_created_in_sheet"] = True
        print(f"✅ Ticket created in sheet: {st.session_state['ticket_id']}")
        
    except Exception as e:
        print(f"❌ Failed to create ticket in sheet: {e}")

def update_ticket_with_full_conversation():
    """Update ticket_content with full conversation WITHOUT overwriting sentiment"""
    try:
        sheet = connect_ticket_sheet()
        if not sheet:
            return False
        
        # Get full conversation
        full_conversation = st.session_state["chatbot"].get_full_conversation(st.session_state["user_email"])
        if not full_conversation:
            return False
        
        ticket_id = str(st.session_state["ticket_id"])
        
        # Update ONLY ticket_content
        update_ticket_cells(
            sheet,
            ticket_id,
            {"ticket_content": full_conversation[:5000]}
        )
        
        # Update unique articles
        all_articles = st.session_state.get("suggested_articles", [])
        unique_articles = []
        seen = set()
        for article in all_articles:
            article_lower = article.lower().strip()
            if article_lower not in seen:
                seen.add(article_lower)
                unique_articles.append(article)
        
        suggested_articles_str = ", ".join(unique_articles[:5])
        if suggested_articles_str:
            update_ticket_cells(
                sheet,
                ticket_id,
                {"Suggested Article": suggested_articles_str}
            )
        
        print(f"✅ Ticket updated with full conversation")
        return True
        
    except Exception as e:
        print(f"❌ Failed to update ticket: {e}")
        return False

def check_email_config():
    """Check if email alerts are configured"""
    if not ALERT_EMAIL_FROM or not ALERT_EMAIL_PASSWORD:
        return False
    return True

def add_alert_to_sidebar(alert_type: str, message: str, query: str, priority: str = "medium"):
    """Add alert to sidebar display with automatic numbering"""
    st.session_state["alert_counter"] += 1
    
    new_alert = {
        "id": st.session_state["alert_counter"],
        "type": alert_type,
        "message": message,
        "timestamp": datetime.now(),
        "priority": priority,
        "query": query[:100],
        "ticket_id": st.session_state.get("ticket_id", "N/A")
    }
    
    if "active_alerts" not in st.session_state:
        st.session_state["active_alerts"] = []
    
    st.session_state["active_alerts"].append(new_alert)
    
    # Keep only last 10 alerts
    if len(st.session_state["active_alerts"]) > 10:
        st.session_state["active_alerts"] = st.session_state["active_alerts"][-10:]
    
    return new_alert

def process_user_message(user_query: str) -> dict | None:
    """Process user message - emails are now sent automatically from rag.py"""
    try:
        update_activity()
        chatbot = st.session_state["chatbot"]
        user_email = st.session_state["user_email"]
        
        # Check email configuration
        email_configured = check_email_config()
        if not email_configured:
            st.warning("⚠️ Email alerts are not configured. Configure ALERT_EMAIL_FROM and ALERT_EMAIL_PASSWORD in .env")
        
        print(f"\n{'='*80}")
        print(f"🔍 PROCESSING USER MESSAGE IN CHAT.PY")
        print(f"{'='*80}")
        print(f"User: {user_email}")
        print(f"Query: {user_query}")
        print(f"Email Configured: {email_configured}")
        print(f"{'='*80}\n")
        
        # Process the message - THIS NOW SENDS EMAILS AUTOMATICALLY IN RAG.PY
        result = chatbot.process_message(user_id=user_email, message=user_query, stream_callback=None)
        
        if result and result.get("ticket_id"):
            st.session_state["ticket_id"] = result["ticket_id"]
            st.session_state["current_category"] = result.get("category") or st.session_state["current_category"]
        
        confidence = result.get("confidence", 0.0)
        
        # Check for satisfaction (auto-detected)
        if result.get("is_satisfied", False):
            st.success("✅ Ticket marked as Resolved - Thank you!")
            st.session_state["chat_locked"] = True
            update_ticket_with_full_conversation()
        
        # Check for escalation (auto-detected dissatisfaction)
        if result.get("escalated", False):
            st.warning("🚨 Your ticket has been escalated to human support")
            st.session_state["chat_locked"] = True
            update_ticket_with_full_conversation()
        
        # Display alerts in sidebar (emails already sent from rag.py)
        if result.get("is_duplicate", False):
            alert_message = "🔄 Duplicate query detected - You've asked this question multiple times"
            add_alert_to_sidebar("duplicate_query", alert_message, user_query, "high")
            st.toast(f"🚨 {alert_message}", icon="⚠️")
            if email_configured:
                st.toast(f"📧 Alert email sent for duplicate query", icon="✅")
        
        if result.get("is_global_duplicate", False):
            alert_message = f"🌍 This query has been asked by {result.get('global_duplicate_count', 0)} users"
            add_alert_to_sidebar("duplicate_query_global", alert_message, user_query, "high")
            st.toast(f"🚨 {alert_message}", icon="⚠️")
            if email_configured:
                st.toast(f"📧 Alert email sent for global duplicate query", icon="✅")
        
        if result.get("low_confidence", False):
            alert_message = f"⚠️ Low confidence ({confidence:.1%}) detected for your query"
            add_alert_to_sidebar("low_confidence", alert_message, user_query, "high")
            st.toast(f"🚨 {alert_message}", icon="⚠️")
            if email_configured:
                st.toast(f"📧 Alert email sent for low confidence", icon="✅")
        
        if result.get("negative_sentiment", False):
            alert_message = "😟 We detected you might be frustrated. We're here to help!"
            add_alert_to_sidebar("negative_sentiment", alert_message, user_query, "medium")
            st.toast(f"🚨 {alert_message}", icon="😟")
        
        # Collect unique suggested articles
        if not result.get("is_casual", False):
            articles = result.get("article_recommendations", [])
            if articles:
                existing = st.session_state.get("suggested_articles", [])
                existing_lower = [a.lower().strip() for a in existing]
                for article in articles:
                    if article.lower().strip() not in existing_lower:
                        existing.append(article)
                        existing_lower.append(article.lower().strip())
                st.session_state["suggested_articles"] = existing
        
        # Add to chat history with alert info
        st.session_state["chat_history"].append({
            "role": "assistant",
            "content": result.get("response", "") if result else "",
            "message_id": str(uuid.uuid4()),
            "timestamp": datetime.now(),
            "category": result.get("category", "NA"),
            "status": result.get("status", "NA"),
            "confidence": float(confidence),
            "articles": result.get("article_recommendations", []),
            "is_casual": bool(result.get("is_casual", False)),
            "alert_triggered": result.get("is_duplicate", False) or result.get("low_confidence", False) or result.get("negative_sentiment", False) or result.get("is_global_duplicate", False),
            "alert_type": None,
        })
        
        return result
        
    except Exception as e:
        st.error(f"Error processing message: {e}")
        import traceback
        traceback.print_exc()
        return None

def save_final_feedback(feedback: str):
    """Save feedback to sheet and send email for 'not helpful'"""
    try:
        # Update ticket with full conversation first
        update_ticket_with_full_conversation()
        
        normalized = normalize_feedback_value(feedback)
        if not normalized:
            st.warning("Invalid feedback value")
            return
        
        ticket_id = str(st.session_state["ticket_id"])
        full_conversation = st.session_state["chatbot"].get_full_conversation(st.session_state["user_email"])
        
        # Use the update_ticket_feedback function from rag.py which handles everything
        success = update_ticket_feedback(ticket_id, feedback, full_conversation)
        
        if success:
            st.session_state["last_feedback"] = normalized
            
            if normalized == "helpful":
                # Mark ticket as resolved
                sheet = connect_ticket_sheet()
                if sheet:
                    update_ticket_cells(sheet, ticket_id, {"ticket_status": "Resolved"})
                st.success("✅ Thank you for your feedback! Ticket marked as Resolved.")
            
            elif normalized == "not helpful":
                st.info("📝 Feedback saved. Our team will review your conversation and reach out to help.")
                if check_email_config():
                    st.toast("📧 Alert email sent to support team", icon="✅")
            
            st.session_state["chat_locked"] = True
            st.session_state["chatbot"].end_user_session(st.session_state["user_email"])
        else:
            st.error("Could not save feedback")
        
    except Exception as e:
        st.error(f"Could not save feedback: {e}")
        import traceback
        traceback.print_exc()

def end_chat_with_feedback():
    """Show feedback dialog when ending chat"""
    st.subheader("How was your experience?")
    st.write("Please provide feedback before ending the chat")
    
    feedback_col1, feedback_col2 = st.columns(2)
    with feedback_col1:
        if st.button("👍 Helpful", use_container_width=True, key="end_helpful"):
            save_final_feedback("helpful")
            return True
    
    with feedback_col2:
        if st.button("👎 Not Helpful", use_container_width=True, key="end_not_helpful"):
            save_final_feedback("not helpful")
            return True
    
    return False

def render_welcome():
    with st.chat_message("assistant"):
        st.write("Welcome to Smart Support! Ask any question or click a sample query from the sidebar.")
        
def render_chat_history():
    """Render chat history with alert badges"""
    for m in st.session_state["chat_history"]:
        with st.chat_message("user" if m["role"] == "user" else "assistant"):
            st.write(m["content"])
            
            if m["role"] == "assistant":
                # Show metadata for assistant messages
                if not m.get("is_casual", False):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        cat = m.get("category", "NA")
                        st.caption(f"📂 {cat}")
                    with col2:
                        conf = m.get("confidence", 0.0)
                        conf_color = "🟢" if conf >= 0.7 else "🟡" if conf >= 0.4 else "🔴"
                        st.caption(f"{conf_color} {conf:.0%}")
                    with col3:
                        status = m.get("status", "NA")
                        st.caption(f"📊 {status}")
                
                # Show alert badge if triggered
                if m.get("alert_triggered", False):
                    st.warning("⚠️ Alert triggered for this response")
                
                # Show articles
                articles = m.get("articles", [])
                if articles:
                    with st.expander("📚 Suggested Articles", expanded=False):
                        for i, article in enumerate(articles, 1):
                            st.write(f"{i}. {article}")

# Main Chat Interface
start_user_session()

# Sidebar
with st.sidebar:
    
    # Sample Queries
    st.subheader("💡 Sample Queries")
    for i, sample in enumerate(SAMPLE_QUERIES):
        if st.button(sample, key=f"sample_{i}", use_container_width=True):
            st.session_state["chat_history"].append({
                "role": "user",
                "content": sample,
                "message_id": str(uuid.uuid4()),
                "timestamp": datetime.now()
            })
            
            if not st.session_state.get("ticket_created_in_sheet", False):
                create_ticket_in_sheet()
            
            process_user_message(sample)
            st.rerun()
    
    st.divider()
    
    # Session Controls
    st.subheader("🎛️ Session")
    
    if not st.session_state["chat_locked"]:
        # End Chat button - triggers feedback dialog
        if st.button("🛑 End Chat", use_container_width=True, type="primary"):
            st.session_state["show_feedback"] = True
            st.rerun()
        
        # Clear Chat button - restarts conversation
        if st.button("🗑️ Clear Chat", use_container_width=True):
            # Update ticket with full conversation before clearing
            update_ticket_with_full_conversation()
            
            # Clear chat history and reset session
            st.session_state["chat_history"] = []
            st.session_state["suggested_articles"] = []
            st.session_state["active_alerts"] = []
            st.session_state["session_initialized"] = False
            st.session_state["ticket_created_in_sheet"] = False
            st.session_state["ticket_id"] = str(uuid.uuid4())
            st.session_state["show_feedback"] = False
            st.session_state["chat_locked"] = False
            st.session_state["last_feedback"] = ""
            
            # Start new session
            start_user_session()
            st.rerun()
    else:
        st.info("Chat session has ended.")
        if st.button("🔄 Start New Chat", use_container_width=True, type="primary"):
            # Clear chat history and reset session
            st.session_state["chat_history"] = []
            st.session_state["suggested_articles"] = []
            st.session_state["active_alerts"] = []
            st.session_state["session_initialized"] = False
            st.session_state["ticket_created_in_sheet"] = False
            st.session_state["ticket_id"] = str(uuid.uuid4())
            st.session_state["show_feedback"] = False
            st.session_state["chat_locked"] = False
            st.session_state["last_feedback"] = ""
            
            # Start new session
            start_user_session()
            st.rerun()
    
    st.divider()
    
    # Active Alerts Section
    st.subheader("🔔 Active Alerts")
    active_alerts = st.session_state.get("active_alerts", [])
    
    if not active_alerts:
        st.caption("No active alerts")
    else:
        for alert in reversed(active_alerts[-5:]):  # Show last 5 alerts
            priority_icon = "🔴" if alert["priority"] == "high" else "🟡"
            with st.expander(f"{priority_icon} Alert #{alert['id']}", expanded=False):
                st.write(f"**Type:** {alert['type']}")
                st.write(f"**Message:** {alert['message']}")
                st.caption(f"Query: {alert['query']}")
                st.caption(f"Time: {alert['timestamp'].strftime('%H:%M:%S')}")
    
    st.divider()
    
    # Suggested Articles
    if st.session_state.get("suggested_articles"):
        st.subheader("📚 Related Articles")
        for i, article in enumerate(st.session_state["suggested_articles"][:5], 1):
            st.caption(f"{i}. {article}")
    
    st.divider()
    
    # Session Info
    st.caption(f"⏰ Last Activity: {st.session_state['last_activity'].strftime('%H:%M:%S')}")
    
    # Email Config Status
    if check_email_config():
        st.success("📧 Email alerts: Enabled")
    else:
        st.warning("📧 Email alerts: Not configured")

# Show feedback dialog if ending chat
if st.session_state.get("show_feedback", False) and not st.session_state["chat_locked"]:
    if end_chat_with_feedback():
        st.session_state["show_feedback"] = False
        st.rerun()
else:
    # Chat Area
    if len(st.session_state["chat_history"]) == 0:
        render_welcome()
    else:
        render_chat_history()
    
    # User Input
    if not st.session_state["chat_locked"]:
        user_input = st.chat_input("Type your question here...")
        
        if user_input:
            # Add user message to history
            st.session_state["chat_history"].append({
                "role": "user",
                "content": user_input,
                "message_id": str(uuid.uuid4()),
                "timestamp": datetime.now()
            })
            
            # Create ticket in sheet on first message
            if not st.session_state.get("ticket_created_in_sheet", False):
                create_ticket_in_sheet()
            
            # Process and get response
            with st.spinner("Thinking..."):
                process_user_message(user_input)
            
            # Update ticket with full conversation
            update_ticket_with_full_conversation()
            
            st.rerun()
    else:
        st.info("💬 Chat session has ended. Click 'Start New Chat' in the sidebar to continue.")

