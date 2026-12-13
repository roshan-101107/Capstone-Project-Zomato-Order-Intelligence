FRIENDLY_REFUSAL = "I don't have information about that. Please contact support."
SCOPE_NOTE = "I can help with delivery delays, refunds, payments, accounts and our saved policies."

# doc_id: (question shown in the FAQ, friendly answer written from the policy text)
FAQ = {
    "ZPOL-RF-01": ("How do I get a refund for a wrong or missing item?",
                   "If an item is wrong or missing, report it in the app. These refunds are approved within 24 hours of delivery."),
    "ZPOL-RF-02": ("How long will a refund take if I cancel before the restaurant accepts?",
                   "If you cancel before the restaurant accepts your order, you get a full refund to your original payment method within 5 to 7 working days."),
    "ZPOL-RF-03": ("What do I get back if I cancel after cooking has started?",
                   "Once preparation has started, a cancelled order is refunded at most 50 percent of the food value."),
    "ZPOL-DL-01": ("Do I get anything if my order is very late?",
                   "If delivery runs more than 30 minutes past the promised time, a delay credit of INR 75 is added to your wallet."),
    "ZPOL-DL-02": ("What if I cannot reach the rider?",
                   "If the rider cannot be reached for 10 minutes, our support team reassigns your order to a new rider and keeps you informed."),
    "ZPOL-PY-01": ("Money was deducted but my order was not placed.",
                   "If money is debited but the order is not placed, the amount is reversed automatically within 3 working days."),
    "ZPOL-PY-02": ("Can I pay cash on delivery for a big order?",
                   "Cash on delivery is not available for orders above INR 3,000."),
    "ZPOL-AC-01": ("How do I delete my account?",
                   "Account deletion requests are completed within 30 days. Only invoices that the law requires us to keep are retained."),
    "ZPOL-AC-02": ("How do I change my phone number?",
                   "To change your registered phone number, an OTP is sent to both your old and your new number."),
    "ZPOL-QL-01": ("How long do I have to complain about food quality?",
                   "Please raise food-quality complaints within 2 hours of delivery, with a written description of the problem."),
    "ZPOL-QL-02": ("Can I flag an allergy?",
                   "Yes, you can flag a declared allergy at checkout and the restaurant is notified. Cross-contact cannot be guaranteed, though."),
    "ZPOL-PR-01": ("Can I use two promo codes on one order?",
                   "Only one promo code can be applied to an order, and stacking codes is not allowed."),
    "ZPOL-PR-02": ("Do Gold members get free delivery?",
                   "Gold members get free delivery on orders above INR 199 within 5 km of the restaurant."),
    "ZPOL-SF-01": ("How does contactless delivery work?",
                   "The rider leaves the bag at your door and shares a photo of the drop point inside the app."),
    "ZPOL-SF-02": ("Why might a rider call me late at night?",
                   "For orders placed after 11 pm, riders may call to confirm your address before pickup, for safety."),
    "ZPOL-GC-04": ("How long is a gift card valid?",
                   "Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash."),
    "ZPOL-RP-07": ("How do restaurant partners dispute a cancellation?",
                   "Restaurant partners dispute a cancellation by submitting form ZF-330 within 48 hours of the cancellation."),
    "ZPOL-RP-09": ("When are restaurant partners paid?",
                   "Restaurant partners are paid out every Tuesday for orders completed in the previous week."),
}

OPENERS = {
    "RF": "I'm sorry about the trouble with your order.",
    "DL": "I'm sorry your delivery isn't going as planned.",
    "PY": "Sorry about the payment trouble.",
    "AC": "Happy to help with your account.",
    "QL": "I'm sorry the food wasn't up to standard.",
}
WEAK_MATCH = "This is the closest policy I found, so if it does not answer your question, please contact support."


def compose_reply(doc_id, weak_match=False):
    group = doc_id.split("-")[1]
    parts = [OPENERS[group]] if group in OPENERS else []
    parts.append(FAQ[doc_id][1])
    parts.append(WEAK_MATCH if weak_match else "Is there anything else I can help you with?")
    return " ".join(parts)