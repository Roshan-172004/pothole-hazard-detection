"""Sample dataset for spam detection."""

import csv
from pathlib import Path

import config

# Sample emails
SAMPLE_EMAILS = [
    # Non-spam examples
    ("Hi John, Let's schedule a meeting for next week to discuss the project.", 0),
    ("Your order #12345 has been shipped. Track it here.", 0),
    ("Meeting reminder: Project update at 3 PM today.", 0),
    ("Can you review the attached document and provide feedback?", 0),
    ("Thank you for your purchase. Your receipt is attached.", 0),
    ("The quarterly report is ready for review.", 0),
    ("Please find the updated contract in the attachment.", 0),
    ("Hi, I wanted to follow up on our earlier conversation.", 0),
    ("Your appointment is confirmed for tomorrow at 10 AM.", 0),
    ("Here are the meeting notes from today's discussion.", 0),
    
    # Spam examples
    ("CONGRATULATIONS! You have won $1,000,000! Click here to claim your prize!", 1),
    ("URGENT: Verify your account immediately or it will be suspended!", 1),
    ("Click here for FREE money! Limited time offer!", 1),
    ("You've been selected as a winner! Act now!", 1),
    ("Update your payment information immediately to avoid suspension!", 1),
    ("AMAZING OFFER: Get 90% off everything! Click now!", 1),
    ("Confirm your identity by clicking this link NOW!", 1),
    ("UNBELIEVABLE! Make $5000 per week from home! This works!!!", 1),
    ("Win a FREE iPhone! Click here!!! Limited spots available!!!", 1),
    ("Your account has been restricted! Click to restore access NOW!", 1),
    
    # More non-spam
    ("Here is the document you requested.", 0),
    ("Let me know if you have any questions about the proposal.", 0),
    ("The files are ready for download from the shared drive.", 0),
    ("Thanks for attending the presentation.", 0),
    ("I'll send you the updated version by end of day.", 0),
    
    # More spam
    ("MASSIVE DISCOUNT! 80% OFF! Use code SPAM at checkout!", 1),
    ("You MUST see this! It will change your life!", 1),
    ("Do NOT miss out! Offer expires in 1 hour!!!", 1),
    ("Get rich quick! Proven system inside!", 1),
    ("Work from home and earn $10000 monthly! No experience needed!", 1),
]


def create_sample_dataset():
    """
    Create sample dataset CSV file.
    """
    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    filepath = config.RAW_DATA_DIR / 'emails.csv'
    
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['text', 'label'])
        for text, label in SAMPLE_EMAILS:
            writer.writerow([text, label])
    
    print(f"✅ Sample dataset created at {filepath}")
    print(f"   Total samples: {len(SAMPLE_EMAILS)}")
    print(f"   Spam samples: {sum(label for _, label in SAMPLE_EMAILS)}")
    print(f"   Non-spam samples: {len(SAMPLE_EMAILS) - sum(label for _, label in SAMPLE_EMAILS)}")


if __name__ == '__main__':
    create_sample_dataset()
