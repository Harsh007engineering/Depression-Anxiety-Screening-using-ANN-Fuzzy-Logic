"""
Clinical Rubric Constants & DASS-21 Questionnaire Definitions
Author: Soft Computing Project Team
Focus: Depression & Anxiety Screening using ANN & Fuzzy Logic
"""

DASS21_QUESTIONS = [
    {"id": 1, "subscale": "Stress", "text": "I found it hard to wind down"},
    {"id": 2, "subscale": "Anxiety", "text": "I was aware of dryness of my mouth"},
    {"id": 3, "subscale": "Depression", "text": "I couldn't seem to experience any positive feeling at all"},
    {"id": 4, "subscale": "Anxiety", "text": "I experienced breathing difficulty (e.g. excessively rapid breathing, breathlessness in the absence of physical exertion)"},
    {"id": 5, "subscale": "Depression", "text": "I found it difficult to work up the initiative to do things"},
    {"id": 6, "subscale": "Stress", "text": "I tended to over-react to situations"},
    {"id": 7, "subscale": "Anxiety", "text": "I experienced trembling (e.g. in the hands)"},
    {"id": 8, "subscale": "Stress", "text": "I felt that I was using a lot of nervous energy"},
    {"id": 9, "subscale": "Anxiety", "text": "I was worried about situations in which I might panic and make a fool of myself"},
    {"id": 10, "subscale": "Depression", "text": "I felt that I had nothing to look forward to"},
    {"id": 11, "subscale": "Stress", "text": "I found myself getting agitated"},
    {"id": 12, "subscale": "Stress", "text": "I found it difficult to relax"},
    {"id": 13, "subscale": "Depression", "text": "I felt down-hearted and blue"},
    {"id": 14, "subscale": "Stress", "text": "I was intolerant of anything that kept me from getting on with what I was doing"},
    {"id": 15, "subscale": "Anxiety", "text": "I felt I was close to panic"},
    {"id": 16, "subscale": "Depression", "text": "I was unable to become enthusiastic about anything"},
    {"id": 17, "subscale": "Depression", "text": "I felt I wasn't worth much as a person"},
    {"id": 18, "subscale": "Stress", "text": "I felt that I was rather touchy"},
    {"id": 19, "subscale": "Anxiety", "text": "I was aware of the action of my heart in the absence of physical exertion (e.g. sense of heart rate increase, heart missing a beat)"},
    {"id": 20, "subscale": "Anxiety", "text": "I felt scared without any good reason"},
    {"id": 21, "subscale": "Depression", "text": "I felt that life was meaningless"}
]

# Official Lovibond & Lovibond (1995) mapping from DASS-21 order (Q1..Q21)
# to corresponding DASS-42 item numbers (1-indexed: Q1A..Q42A in OpenPsychometrics).
DASS21_TO_DASS42_ITEMS = [
    22,  # Q1  (Stress):     I found it hard to wind down
    2,   # Q2  (Anxiety):    I was aware of dryness of my mouth
    3,   # Q3  (Depression): I couldn't seem to experience any positive feeling at all
    4,   # Q4  (Anxiety):    I experienced breathing difficulty
    42,  # Q5  (Depression): I found it difficult to work up the initiative to do things
    6,   # Q6  (Stress):     I tended to over-react to situations
    41,  # Q7  (Anxiety):    I experienced trembling (e.g. in the hands)
    12,  # Q8  (Stress):     I felt that I was using a lot of nervous energy
    40,  # Q9  (Anxiety):    I was worried about situations in which I might panic
    10,  # Q10 (Depression): I felt that I had nothing to look forward to
    39,  # Q11 (Stress):     I found myself getting agitated
    8,   # Q12 (Stress):     I found it difficult to relax
    26,  # Q13 (Depression): I felt down-hearted and blue
    35,  # Q14 (Stress):     I was intolerant of anything that kept me from getting on
    28,  # Q15 (Anxiety):    I felt I was close to panic
    31,  # Q16 (Depression): I was unable to become enthusiastic about anything
    17,  # Q17 (Depression): I felt I wasn't worth much as a person
    18,  # Q18 (Stress):     I felt that I was rather touchy
    25,  # Q19 (Anxiety):    I was aware of the action of my heart
    20,  # Q20 (Anxiety):    I felt scared without any good reason
    38,  # Q21 (Depression): I felt that life was meaningless
]

# Full 14-item subscale indices in DASS-42 (1-indexed item numbers)
DASS42_SUBSCALE_ITEMS = {
    "Depression": [3, 5, 10, 13, 16, 17, 21, 24, 26, 31, 34, 37, 38, 42],
    "Anxiety": [2, 4, 7, 9, 15, 19, 20, 23, 25, 28, 30, 36, 40, 41],
    "Stress": [1, 6, 8, 11, 12, 14, 18, 22, 27, 29, 32, 33, 35, 39],
}

SEVERITY_LEVELS = ["Normal", "Mild", "Moderate", "Severe", "Extremely Severe"]

CUTOFFS = {
    "Depression": [
        (0, 9, "Normal", 0),
        (10, 13, "Mild", 1),
        (14, 20, "Moderate", 2),
        (21, 27, "Severe", 3),
        (28, 42, "Extremely Severe", 4),
    ],
    "Anxiety": [
        (0, 7, "Normal", 0),
        (8, 9, "Mild", 1),
        (10, 14, "Moderate", 2),
        (15, 19, "Severe", 3),
        (20, 42, "Extremely Severe", 4),
    ],
    "Stress": [
        (0, 14, "Normal", 0),
        (15, 18, "Mild", 1),
        (19, 25, "Moderate", 2),
        (26, 33, "Severe", 3),
        (34, 42, "Extremely Severe", 4),
    ]
}

def score_to_category(score: float, subscale: str):
    """Maps continuous DASS score (0-42) to clinical category label and class index (0-4)."""
    rounded = int(round(score))
    for low, high, label, cid in CUTOFFS[subscale]:
        if low <= rounded <= high:
            return label, cid
    return ("Normal", 0) if rounded < 0 else ("Extremely Severe", 4)
