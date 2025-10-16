# test_tickets.py - FIXED: Uses real logged-in user email
"""
Run this script to create test tickets with various sentiments and scenarios
Now sends alerts to YOUR actual email address
"""

import sys
import os
from datetime import datetime
import time

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from rag import AdvancedChatbot, detect_sentiment

# ✅ FIX: Get real user email from environment or prompt
def get_user_email():
    """Get the actual user's email for testing"""
    import os
    
    # Try to get from environment variable first
    user_email = os.getenv("TEST_USER_EMAIL", "")
    
    if not user_email:
        print("\n" + "="*70)
        print("EMAIL CONFIGURATION")
        print("="*70)
        print("\nPlease enter YOUR email address to receive test alerts.")
        print("This should be the same email you use to login to the app.\n")
        user_email = input("Your email: ").strip()
    
    if not user_email or "@" not in user_email:
        print("\n❌ Invalid email address. Exiting.")
        sys.exit(1)
    
    return user_email


# Test cases with expected sentiments - NOW USES REAL EMAIL
def get_test_cases(real_email: str):
    """Generate test cases using real user email"""
    return [
        {
            "user_id": real_email,
            "test_name": "Happy Customer",
            "messages": [
                "This product is absolutely amazing! I love it so much!",
                "Thank you for the excellent service!",
                "Everything works perfectly!"
            ],
            "expected_sentiment": "Positive"
        },
        {
            "user_id": real_email,
            "test_name": "Angry Customer",
            "messages": [
                "This is terrible! The product doesn't work at all!",
                "I'm very disappointed with this purchase",
                "Worst experience ever, completely useless"
            ],
            "expected_sentiment": "Negative"
        },
        {
            "user_id": real_email,
            "test_name": "Neutral Inquiry",
            "messages": [
                "What are your business hours?",
                "Can you provide information about shipping?",
                "How do I track my order?"
            ],
            "expected_sentiment": "Neutral"
        },
        {
            "user_id": real_email,
            "test_name": "Mixed Feedback",
            "messages": [
                "The product quality is great but shipping was slow",
                "I appreciate the customer service but had some issues",
                "Overall satisfied despite minor problems"
            ],
            "expected_sentiment": "Positive"
        },
        {
            "user_id": real_email,
            "test_name": "Technical Issues",
            "messages": [
                "Getting error 404 when trying to login",
                "The website keeps crashing on mobile",
                "Can't access my account, server timeout error"
            ],
            "expected_sentiment": "Negative"
        },
        {
            "user_id": real_email,
            "test_name": "Duplicate Query Test",
            "messages": [
                "When will my order arrive?",
                "When will my order arrive?",
                "When will my order arrive?"
            ],
            "expected_sentiment": "Neutral",
            "trigger_alert": True
        },
        {
            "user_id": real_email,
            "test_name": "Refund Request",
            "messages": [
                "I need to return this item and get a refund",
                "What's your return policy?",
                "How long does the refund process take?"
            ],
            "expected_sentiment": "Neutral"
        },
        {
            "user_id": real_email,
            "test_name": "Enthusiastic Fan",
            "messages": [
                "Absolutely brilliant! Best purchase I've made this year!",
                "I'm so happy with this, will definitely recommend!",
                "Outstanding quality and fantastic customer support!"
            ],
            "expected_sentiment": "Positive"
        },
        {
            "user_id": real_email,
            "test_name": "Frustrated Buyer",
            "messages": [
                "This is ridiculous! I've been waiting for weeks!",
                "Horrible experience, never ordering again",
                "Completely unacceptable service and product quality"
            ],
            "expected_sentiment": "Negative"
        },
        {
            "user_id": real_email,
            "test_name": "Casual Inquiry",
            "messages": [
                "Do you have this item in stock?",
                "What colors are available?",
                "Can I get a price quote?"
            ],
            "expected_sentiment": "Neutral"
        }
    ]


def test_sentiment_detection(test_cases):
    """Test sentiment detection on sample queries"""
    print("\n" + "="*70)
    print("TESTING SENTIMENT DETECTION")
    print("="*70 + "\n")
    
    for i, test_case in enumerate(test_cases, 1):
        test_name = test_case["test_name"]
        expected = test_case["expected_sentiment"]
        message = test_case["messages"][0]
        
        detected = detect_sentiment(message)
        status = "✅ PASS" if detected == expected else "❌ FAIL"
        
        print(f"Test {i}: {test_name}")
        print(f"  Message: {message[:60]}...")
        print(f"  Expected: {expected}")
        print(f"  Detected: {detected}")
        print(f"  Status: {status}\n")


def create_test_tickets(test_cases):
    """Create test tickets in the system"""
    print("\n" + "="*70)
    print("CREATING TEST TICKETS")
    print("="*70 + "\n")
    
    bot = AdvancedChatbot()
    results = []
    
    for i, test_case in enumerate(test_cases, 1):
        user_id = test_case["user_id"]
        test_name = test_case["test_name"]
        messages = test_case["messages"]
        expected_sentiment = test_case["expected_sentiment"]
        will_trigger_alert = test_case.get("trigger_alert", False)
        
        print(f"\nTest Case {i}: {test_name}")
        print(f"Expected Sentiment: {expected_sentiment}")
        if will_trigger_alert:
            print(f"⚠️  This test will trigger an email alert to: {user_id}")
        print("-" * 70)
        
        ticket_id = None
        
        for j, message in enumerate(messages, 1):
            print(f"\n  Message {j}: {message}")
            
            try:
                result = bot.process_message(user_id=user_id, message=message)
                
                if j == 1:
                    ticket_id = result.get("ticket_id")
                    print(f"  Ticket ID: {ticket_id}")
                
                category = result.get("category", "Unknown")
                response_preview = result.get("response", "")[:100]
                
                print(f"  Category: {category}")
                print(f"  Response: {response_preview}...")
                
                time.sleep(0.5)
                
            except Exception as e:
                print(f"  ❌ Error: {e}")
                continue
        
        results.append({
            "test_name": test_name,
            "user_id": user_id,
            "ticket_id": ticket_id,
            "expected_sentiment": expected_sentiment,
            "message_count": len(messages)
        })
        
        print(f"\n  ✅ Completed test case: {test_name}")
        time.sleep(1)
    
    return results


def print_summary(results, user_email):
    """Print summary of test results"""
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70 + "\n")
    
    print(f"Test User Email: {user_email}")
    print(f"Total test cases: {len(results)}")
    print(f"Total tickets created: {len([r for r in results if r['ticket_id']])}\n")
    
    print("Ticket IDs Created:")
    print("-" * 70)
    for i, result in enumerate(results, 1):
        ticket_id = result['ticket_id'] or "Failed to create"
        test_name = result['test_name']
        sentiment = result['expected_sentiment']
        print(f"{i}. {test_name}")
        print(f"   Ticket: {ticket_id}")
        print(f"   Expected Sentiment: {sentiment}\n")


def verify_in_sheet():
    """Instructions for manual verification"""
    print("\n" + "="*70)
    print("MANUAL VERIFICATION STEPS")
    print("="*70 + "\n")
    
    print("1. Open your Google Sheet 'Ticket'")
    print("2. Verify the following columns contain data:")
    print("   - ticket_id")
    print("   - ticket_by (should show YOUR email)")
    print("   - ticket_category")
    print("   - ticket_content")
    print("   - Ticket Timestamp")
    print("   - Sentiment (should show Positive/Negative/Neutral)")
    print("")
    print("3. Check sentiment distribution:")
    print("   - Should have multiple Positive tickets")
    print("   - Should have multiple Negative tickets")
    print("   - Should have multiple Neutral tickets")
    print("")
    print("4. Check YOUR email inbox:")
    print("   - Should receive 'Duplicate Query Alert' email")
    print("   - Email should have PDF attachment")
    print("")
    print("5. Open Dashboard (dashboard.py):")
    print("   - Refresh the page")
    print("   - Sentiment Analysis chart should show varied colors")
    print("   - Ticket Timeline should show data")
    print("")


def main():
    """Main test execution"""
    print("\n" + "="*70)
    print("TEST TICKET GENERATOR - FIXED VERSION")
    print("AI-Powered Smart Support System")
    print("="*70)
    
    # Get real user email
    user_email = get_user_email()
    
    print(f"\n✅ Using email: {user_email}")
    print(f"📧 Alerts will be sent to this address\n")
    
    confirm = input("Continue with testing? (yes/no): ").strip().lower()
    if confirm not in ['yes', 'y']:
        print("\nTest cancelled.")
        return
    
    # Generate test cases with real email
    test_cases = get_test_cases(user_email)
    
    # Step 1: Test sentiment detection
    test_sentiment_detection(test_cases)
    
    input("\nPress Enter to continue with ticket creation...")
    
    # Step 2: Create test tickets
    results = create_test_tickets(test_cases)
    
    # Step 3: Print summary
    print_summary(results, user_email)
    
    # Step 4: Verification instructions
    verify_in_sheet()
    
    print("\n" + "="*70)
    print("TESTING COMPLETE")
    print("="*70 + "\n")
    
    print("Next Steps:")
    print("1. Check Google Sheet for new tickets")
    print("2. Verify sentiment values are varied")
    print(f"3. Check {user_email} for duplicate query alert")
    print("4. Open dashboard and refresh to see visualizations")
    print("")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()