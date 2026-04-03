"""
AI-Based FAQ Chatbot for College Student Helpdesk
Backend: Python Flask (Vercel Serverless)
AI Technique: NLP Keyword Matching with TF-IDF inspired scoring
"""

from flask import Flask, request, jsonify
import re
import os
from datetime import datetime

app = Flask(__name__)

# ═══════════════════════════════════════════════════════
#  STOP WORDS
# ═══════════════════════════════════════════════════════
STOP_WORDS = {
    'is', 'the', 'a', 'an', 'of', 'to', 'in', 'for', 'on', 'at', 'by',
    'it', 'do', 'me', 'my', 'we', 'us', 'or', 'if', 'so', 'am', 'be',
    'can', 'how', 'what', 'when', 'where', 'who', 'which', 'tell', 'about',
    'please', 'want', 'know', 'need', 'get', 'give', 'show', 'find', 'i',
    'are', 'was', 'were', 'has', 'have', 'had', 'does', 'did', 'will',
    'would', 'could', 'should', 'may', 'might', 'shall', 'this', 'that',
    'these', 'those', 'there', 'here', 'with', 'from', 'into', 'up', 'down'
}

# ═══════════════════════════════════════════════════════
#  KNOWLEDGE BASE — Structured FAQ Data
# ═══════════════════════════════════════════════════════
KNOWLEDGE_BASE = [
    {
        "id": "admission",
        "keywords": ["admission", "admissions", "admit", "enroll", "enrollment",
                     "apply", "application", "entrance", "entry", "register", "registration"],
        "title": "🎓 Admission Process",
        "sections": [
            {
                "heading": "Steps to Apply",
                "type": "ordered_list",
                "items": [
                    "Fill the online application form on the college website (May–July window).",
                    "Upload required documents — mark sheets, ID proof, photographs, category certificate.",
                    "Appear for the entrance exam or merit-based selection (depends on course).",
                    "Attend the counselling session on your allotted date.",
                    "Pay the admission fee and complete document verification to confirm your seat."
                ]
            },
            {
                "heading": "Required Documents",
                "type": "bullet_list",
                "items": [
                    "10th & 12th mark sheets (original + 2 photocopies)",
                    "Transfer Certificate (TC) from previous institution",
                    "Migration Certificate (for inter-university students)",
                    "Passport-size photographs (6 copies)",
                    "Aadhar Card / Government ID proof",
                    "Category certificate (SC/ST/OBC — if applicable)"
                ]
            },
            {
                "heading": "Contact",
                "type": "info",
                "text": "Admission Cell — admissions@college.edu | Helpline: 1800-XXX-XXXX"
            }
        ]
    },
    {
        "id": "exam",
        "keywords": ["exam", "exams", "examination", "timetable", "schedule", "datesheet",
                     "date sheet", "test", "midterm", "endterm", "semester", "paper"],
        "title": "📅 Exam Timetable & Guidelines",
        "sections": [
            {
                "heading": "Exam Schedule",
                "type": "table",
                "headers": ["Exam Type", "Timing", "Duration"],
                "rows": [
                    ["Mid-Semester", "2nd week of March & September", "1.5 hours"],
                    ["End-Semester", "Last week of April & November", "3 hours"],
                    ["Supplementary", "July (re-appearing students)", "3 hours"],
                    ["Internal Assessment", "Continuous (throughout semester)", "Varies"]
                ]
            },
            {
                "heading": "Important Rules",
                "type": "bullet_list",
                "items": [
                    "Carry your college ID card and hall ticket to every exam.",
                    "Reach the exam hall at least 15 minutes before start time.",
                    "Use of electronic devices (phones, smartwatches) is strictly prohibited.",
                    "Detailed date-sheet is published 2 weeks before exams on the student portal."
                ]
            },
            {
                "heading": "Note",
                "type": "info",
                "text": "Exam Cell — exams@college.edu | Check student portal for latest updates."
            }
        ]
    },
    {
        "id": "attendance",
        "keywords": ["attendance", "absent", "present", "leave", "shortage",
                     "proxy", "minimum", "75", "percentage", "biometric"],
        "title": "📋 Attendance Rules & Policy",
        "sections": [
            {
                "heading": "Minimum Requirements",
                "type": "table",
                "headers": ["Attendance %", "Status", "Action"],
                "rows": [
                    ["≥ 75%", "✅ Eligible", "Allowed to sit for exams"],
                    ["65% – 74%", "⚠️ Warning", "Warning notice issued by HOD"],
                    ["50% – 64%", "🔴 Critical", "Parental notification sent"],
                    ["< 50%", "❌ Debarred", "Not allowed to sit for exams"]
                ]
            },
            {
                "heading": "Leave Policy",
                "type": "bullet_list",
                "items": [
                    "Medical leave requires a valid certificate submitted within 7 days.",
                    "Prior approval from HOD is mandatory for planned leaves.",
                    "Attendance is tracked via biometric system & faculty records.",
                    "No proxy attendance — strict disciplinary action if caught."
                ]
            },
            {
                "heading": "Tip",
                "type": "info",
                "text": "Check your attendance anytime on the Student Portal → 'My Attendance' section."
            }
        ]
    },
    {
        "id": "assignment",
        "keywords": ["assignment", "assignments", "submit", "submission", "deadline",
                     "homework", "project", "report", "upload", "lms"],
        "title": "📝 Assignment Submission Guidelines",
        "sections": [
            {
                "heading": "Submission Rules",
                "type": "ordered_list",
                "items": [
                    "Prepare the assignment in PDF format with a proper cover page (Name, Roll No, Subject, Date).",
                    "Upload on the college LMS (Learning Management System) portal before the deadline.",
                    "Deadline is 11:59 PM on the due date — no extensions without HOD approval.",
                    "Get your submission confirmed via the LMS receipt/confirmation email."
                ]
            },
            {
                "heading": "Penalties",
                "type": "table",
                "headers": ["Delay", "Penalty"],
                "rows": [
                    ["1 day late", "10% marks deduction"],
                    ["2 days late", "20% marks deduction"],
                    ["3+ days late", "Assignment rejected (zero marks)"],
                    ["Plagiarism > 30%", "Assignment rejected + disciplinary action"]
                ]
            },
            {
                "heading": "Help",
                "type": "info",
                "text": "LMS login issues? Email itsupport@college.edu for quick resolution."
            }
        ]
    },
    {
        "id": "library",
        "keywords": ["library", "books", "book", "borrow", "reading", "timing",
                     "timings", "hours", "study room", "reference", "journal"],
        "title": "📚 Library Timing & Services",
        "sections": [
            {
                "heading": "Library Hours",
                "type": "table",
                "headers": ["Day", "Timing", "Status"],
                "rows": [
                    ["Monday – Friday", "8:00 AM – 8:00 PM", "✅ Open"],
                    ["Saturday", "9:00 AM – 5:00 PM", "✅ Open"],
                    ["Sunday & Holidays", "Closed", "❌ Closed"]
                ]
            },
            {
                "heading": "Services Available",
                "type": "bullet_list",
                "items": [
                    "Issue up to 4 books for 14 days (renewable once online).",
                    "Access digital journals and e-books via the library portal.",
                    "Quiet study rooms & group discussion rooms (book in advance).",
                    "Photocopy & printing facility at the circulation desk."
                ]
            },
            {
                "heading": "Fines",
                "type": "info",
                "text": "Overdue: ₹5/day per book | Lost books: replacement or 2× MRP payment."
            }
        ]
    },
    {
        "id": "fee",
        "keywords": ["fee", "fees", "payment", "pay", "tuition", "challan",
                     "installment", "refund", "scholarship fee", "upi", "online"],
        "title": "💳 Fee Payment Information",
        "sections": [
            {
                "heading": "Payment Methods",
                "type": "bullet_list",
                "items": [
                    "Online via Student Portal — Debit/Credit Card, Net Banking, UPI.",
                    "Bank Challan — download from portal, pay at designated bank branches.",
                    "Demand Draft — drawn in favour of the college (for offline payments)."
                ]
            },
            {
                "heading": "Fee Schedule",
                "type": "table",
                "headers": ["Item", "Detail"],
                "rows": [
                    ["Semester Fee Deadline", "Within 30 days of semester start"],
                    ["Late Fee", "₹100/day after deadline (max ₹2,000)"],
                    ["Installment Plan", "2-part plan available (apply at Accounts Office)"],
                    ["Refund (within 15 days)", "Full refund on withdrawal"],
                    ["Refund (15–30 days)", "50% refund on withdrawal"],
                    ["Refund (after 30 days)", "No refund"]
                ]
            },
            {
                "heading": "Tip",
                "type": "info",
                "text": "Download fee receipts anytime from Student Portal → 'Fee Statements'."
            }
        ]
    },
    {
        "id": "lab",
        "keywords": ["lab", "labs", "laboratory", "practical", "schedule", "slot",
                     "computer lab", "science lab", "workshop", "experiment"],
        "title": "🔬 Lab Schedule & Rules",
        "sections": [
            {
                "heading": "Lab Timings",
                "type": "table",
                "headers": ["Slot", "Timing", "Days"],
                "rows": [
                    ["Morning Batch", "9:00 AM – 12:00 PM", "As per timetable"],
                    ["Afternoon Batch", "1:00 PM – 4:00 PM", "As per timetable"],
                    ["Extra Lab (weekends)", "10:00 AM – 1:00 PM", "By request only"]
                ]
            },
            {
                "heading": "Lab Rules",
                "type": "ordered_list",
                "items": [
                    "Wear the prescribed lab coat and safety gear at all times.",
                    "Bring your lab manual and observation notebook to every session.",
                    "Complete the experiment and get it signed by the instructor before leaving.",
                    "Maintain cleanliness — return all equipment to its designated place.",
                    "Report any equipment damage immediately to the lab technician."
                ]
            },
            {
                "heading": "Note",
                "type": "info",
                "text": "Lab schedule changes are notified via department notice board & student portal."
            }
        ]
    },
    {
        "id": "placement",
        "keywords": ["placement", "placements", "job", "recruit", "recruitment",
                     "company", "companies", "campus", "interview", "career",
                     "package", "salary", "offer", "hire", "hiring"],
        "title": "💼 Campus Placement Information",
        "sections": [
            {
                "heading": "Placement Highlights",
                "type": "table",
                "headers": ["Metric", "Details"],
                "rows": [
                    ["Companies Visiting", "150+ per year"],
                    ["Average Package", "₹5.5 LPA"],
                    ["Highest Package", "₹28 LPA (2025 batch)"],
                    ["Top Recruiters", "TCS, Infosys, Wipro, Accenture, Amazon, Deloitte"]
                ]
            },
            {
                "heading": "Eligibility Criteria",
                "type": "bullet_list",
                "items": [
                    "Minimum 60% aggregate marks (no active backlogs).",
                    "Must be registered on the Placement Portal before August.",
                    "Attendance in pre-placement training sessions is mandatory.",
                    "Professional conduct during interviews is expected."
                ]
            },
            {
                "heading": "Preparation Support",
                "type": "bullet_list",
                "items": [
                    "Aptitude & soft-skills training from 5th semester onward.",
                    "Mock interviews and resume-building workshops.",
                    "Industry expert guest lectures and webinars.",
                    "Previous years' interview question banks on the portal."
                ]
            },
            {
                "heading": "Contact",
                "type": "info",
                "text": "Training & Placement Cell — placement@college.edu"
            }
        ]
    },
    {
        "id": "hostel",
        "keywords": ["hostel", "room", "accommodation", "mess", "warden",
                     "hostel fee", "roommate", "curfew", "staying", "stay"],
        "title": "🏠 Hostel Information",
        "sections": [
            {
                "heading": "Room Types & Fees",
                "type": "table",
                "headers": ["Room Type", "Occupancy", "Annual Fee"],
                "rows": [
                    ["Standard", "Triple Sharing", "₹60,000"],
                    ["Semi-Premium", "Double Sharing", "₹72,000"],
                    ["Premium", "Single Occupancy", "₹90,000"]
                ]
            },
            {
                "heading": "Hostel Timings",
                "type": "bullet_list",
                "items": [
                    "Gate closes: 9:00 PM (weekdays), 10:00 PM (weekends).",
                    "Mess Timings — Breakfast: 7–9 AM | Lunch: 12–2 PM | Dinner: 7–9 PM.",
                    "Night study room available till 2:00 AM."
                ]
            },
            {
                "heading": "Facilities",
                "type": "bullet_list",
                "items": [
                    "24/7 Wi-Fi, hot water, laundry service.",
                    "Common room with TV, indoor games, and reading area.",
                    "Gym and outdoor sports area access.",
                    "In-house medical room with first-aid facilities."
                ]
            },
            {
                "heading": "Contact",
                "type": "info",
                "text": "Hostel Warden's Office — hostel@college.edu"
            }
        ]
    },
    {
        "id": "scholarship",
        "keywords": ["scholarship", "scholarships", "financial aid", "merit",
                     "freeship", "stipend", "grant", "aid", "concession"],
        "title": "🎓 Scholarship Opportunities",
        "sections": [
            {
                "heading": "Available Scholarships",
                "type": "table",
                "headers": ["Scholarship", "Eligibility", "Benefit"],
                "rows": [
                    ["Merit Scholarship", "Top 5% (CGPA based)", "Up to ₹50,000/year"],
                    ["Need-Based Aid", "Family income < ₹3 LPA", "Up to 50% tuition waiver"],
                    ["Govt. Scholarship", "SC/ST/OBC/Minority", "Via state scholarship portal"],
                    ["Sports Scholarship", "National/State level", "Full tuition + hostel"]
                ]
            },
            {
                "heading": "How to Apply",
                "type": "ordered_list",
                "items": [
                    "Check eligibility on the Scholarship Portal.",
                    "Fill the online application form with accurate details.",
                    "Upload income certificate, academic records, and category proof.",
                    "Submit before the deadline — usually August 31 each year.",
                    "Track your application status on the portal dashboard."
                ]
            },
            {
                "heading": "Help",
                "type": "info",
                "text": "Scholarship Cell — Room 105, Admin Block | scholarship@college.edu"
            }
        ]
    },
    {
        "id": "transport",
        "keywords": ["transport", "bus", "shuttle", "route", "pick", "drop", "vehicle", "commute"],
        "title": "🚌 Transport Facility",
        "sections": [
            {
                "heading": "Bus Service Details",
                "type": "table",
                "headers": ["Detail", "Information"],
                "rows": [
                    ["Total Routes", "15+ covering major city areas"],
                    ["Morning Pick-up", "7:00 AM – 8:30 AM"],
                    ["Evening Drop", "4:30 PM & 6:00 PM"],
                    ["Annual Fee", "₹15,000 – ₹25,000 (distance based)"]
                ]
            },
            {
                "heading": "Rules",
                "type": "bullet_list",
                "items": [
                    "Bus pass is mandatory — collect from the Transport Office.",
                    "Board and alight only at designated stops.",
                    "Report route issues to the Transport Coordinator."
                ]
            }
        ]
    },
    {
        "id": "clubs",
        "keywords": ["club", "clubs", "event", "events", "fest", "festival",
                     "extracurricular", "cultural", "technical", "hackathon", "activity"],
        "title": "🎉 Student Clubs & Events",
        "sections": [
            {
                "heading": "Active Clubs",
                "type": "table",
                "headers": ["Club", "Focus Area", "Activities"],
                "rows": [
                    ["🖥 Coding Club", "Technical", "Hackathons, competitive coding, workshops"],
                    ["🎨 Arts & Design", "Creative", "Poster design, digital art exhibitions"],
                    ["🎵 Music & Dance", "Cultural", "Performances, band nights, choreography"],
                    ["📸 Photography", "Creative", "Photo walks, exhibitions, contests"],
                    ["🗣 Debate & MUN", "Literary", "Debates, Model UN, public speaking"],
                    ["🤖 Robotics Club", "Technical", "Bot-building, IoT projects, tech expo"]
                ]
            },
            {
                "heading": "Major Annual Fests",
                "type": "bullet_list",
                "items": [
                    "TechFusion (September) — Annual technical festival with 20+ events.",
                    "Rhapsody (February) — Annual cultural festival with 30+ events.",
                    "Sports Meet (January) — Inter-departmental sports competition."
                ]
            },
            {
                "heading": "Join",
                "type": "info",
                "text": "Register through the Student Council page on the college portal."
            }
        ]
    },
    {
        "id": "contact",
        "keywords": ["contact", "phone", "email", "helpline", "number", "reach",
                     "office", "address", "call", "support"],
        "title": "📞 Contact Information",
        "sections": [
            {
                "heading": "Department Contacts",
                "type": "table",
                "headers": ["Department", "Email", "Phone"],
                "rows": [
                    ["Main Office", "info@college.edu", "1800-XXX-XXXX"],
                    ["Admission Cell", "admissions@college.edu", "Ext. 101"],
                    ["Exam Cell", "exams@college.edu", "Ext. 102"],
                    ["Placement Cell", "placement@college.edu", "Ext. 201"],
                    ["IT Support", "itsupport@college.edu", "Ext. 301"],
                    ["Hostel Office", "hostel@college.edu", "Ext. 401"]
                ]
            },
            {
                "heading": "Address",
                "type": "info",
                "text": "XYZ College of Engineering, University Road, City – 400001 | Office Hours: Mon–Fri, 9 AM – 5 PM"
            }
        ]
    },
    {
        "id": "greeting",
        "keywords": ["hello", "hi", "hey", "good morning", "good evening",
                     "good afternoon", "greetings", "howdy", "start"],
        "title": "👋 Hello!",
        "sections": [
            {
                "heading": "Welcome to CampusBot AI",
                "type": "text",
                "text": "I'm your friendly college helpdesk assistant, powered by AI. I can help you with a wide range of college-related queries!"
            },
            {
                "heading": "Topics I Can Help With",
                "type": "bullet_list",
                "items": [
                    "🎓 Admission Process",
                    "📅 Exam Timetable & Guidelines",
                    "📋 Attendance Rules",
                    "📝 Assignment Submission",
                    "📚 Library Services",
                    "💳 Fee Payment",
                    "🔬 Lab Schedule",
                    "💼 Placements",
                    "🏠 Hostel Info",
                    "🎓 Scholarships"
                ]
            },
            {
                "heading": "Tip",
                "type": "info",
                "text": "Type your question or click a topic from the sidebar to get started!"
            }
        ]
    },
    {
        "id": "thanks",
        "keywords": ["thank", "thanks", "thankyou", "thank you", "appreciated", "helpful"],
        "title": "😊 You're Welcome!",
        "sections": [
            {
                "heading": "",
                "type": "text",
                "text": "I'm glad I could help! If you have more questions, feel free to ask anytime. Good luck with your studies! 🎓"
            }
        ]
    },
    {
        "id": "bye",
        "keywords": ["bye", "goodbye", "see you", "later", "exit", "quit"],
        "title": "👋 Goodbye!",
        "sections": [
            {
                "heading": "",
                "type": "text",
                "text": "Have a great day ahead! Remember, I'm here 24/7 whenever you need help. See you soon! 🌟"
            }
        ]
    }
]


# ═══════════════════════════════════════════════════════
#  NLP PROCESSING FUNCTIONS
# ═══════════════════════════════════════════════════════

def preprocess(text):
    """Lowercase, remove punctuation, tokenize"""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    tokens = text.split()
    return [t for t in tokens if len(t) > 1]


def simple_stem(word):
    """Basic suffix-stripping stemmer"""
    if len(word) <= 3:
        return word
    word = re.sub(r'ies$', 'y', word)
    word = re.sub(r'es$', '', word)
    word = re.sub(r's$', '', word)
    word = re.sub(r'ing$', '', word)
    word = re.sub(r'tion$', 't', word)
    word = re.sub(r'ment$', '', word)
    return word


def find_best_match(user_input):
    """
    AI Matching Engine:
    - Tokenizes user input and removes stop words
    - Applies stemming for better matching
    - Scores each FAQ entry using keyword relevance
    - Returns the best match above the confidence threshold
    """
    tokens = preprocess(user_input)
    meaningful = [t for t in tokens if t not in STOP_WORDS]
    stemmed = [simple_stem(t) for t in meaningful]

    best_score = 0
    best_match = None

    for entry in KNOWLEDGE_BASE:
        score = 0

        for token in meaningful:
            for keyword in entry["keywords"]:
                # Exact match — highest weight
                if token == keyword:
                    score += 3
                    continue
                # Stem match
                if simple_stem(token) == simple_stem(keyword):
                    score += 2.5
                    continue
                # Substring / partial match
                if keyword in token or token in keyword:
                    score += 1.5

        # Bonus for multi-word phrase matches
        lower_input = user_input.lower()
        for keyword in entry["keywords"]:
            if ' ' in keyword and keyword in lower_input:
                score += 4

        if score > best_score:
            best_score = score
            best_match = entry

    # Confidence threshold
    if best_score < 1.5:
        return None, best_score

    return best_match, best_score


# ═══════════════════════════════════════════════════════
#  LOAD HTML TEMPLATE
# ═══════════════════════════════════════════════════════

def get_html():
    """Load HTML from templates/index.html"""
    template_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'templates', 'index.html')
    with open(template_path, 'r', encoding='utf-8') as f:
        return f.read()


# ═══════════════════════════════════════════════════════
#  FLASK ROUTES
# ═══════════════════════════════════════════════════════

@app.route('/')
def index():
    """Serve the chatbot frontend"""
    return get_html()


@app.route('/chat', methods=['POST'])
def chat():
    """Process user message and return AI response"""
    data = request.get_json()
    user_message = data.get('message', '').strip()

    if not user_message:
        return jsonify({
            "status": "error",
            "message": "Please type a message."
        })

    match, confidence = find_best_match(user_message)

    if match:
        return jsonify({
            "status": "success",
            "confidence": round(confidence, 2),
            "title": match["title"],
            "sections": match["sections"],
            "matched_id": match["id"],
            "timestamp": datetime.now().strftime("%I:%M %p")
        })
    else:
        return jsonify({
            "status": "no_match",
            "confidence": round(confidence, 2),
            "title": "🤔 I couldn't find a match",
            "sections": [
                {
                    "heading": "I can help with these topics",
                    "type": "bullet_list",
                    "items": [
                        "🎓 Admission Process",
                        "📅 Exam Timetable",
                        "📋 Attendance Rules",
                        "📝 Assignment Submission",
                        "📚 Library Timing",
                        "💳 Fee Payment",
                        "🔬 Lab Schedule",
                        "💼 Placements",
                        "🏠 Hostel Info",
                        "🎓 Scholarships"
                    ]
                },
                {
                    "heading": "Suggestion",
                    "type": "info",
                    "text": "Try rephrasing your question or click a topic from the sidebar."
                }
            ],
            "timestamp": datetime.now().strftime("%I:%M %p")
        })


@app.route('/topics', methods=['GET'])
def topics():
    """Return list of available topics"""
    topic_list = [
        {"id": entry["id"], "title": entry["title"]}
        for entry in KNOWLEDGE_BASE
        if entry["id"] not in ("greeting", "thanks", "bye")
    ]
    return jsonify(topic_list)
