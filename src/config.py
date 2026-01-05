"""
Configuration & Constants
-------------------------
Central place for column names, journey stage definitions, and default parameters.
Variable names are intentionally descriptive and distinct from typical tutorials.
"""

# ── Column names for the survey / journey dataset ──
COL_RESPONDENT_ID = "respondent_id"
COL_AGE_BRACKET = "age_bracket"
COL_GENDER_LABEL = "gender_label"
COL_CITY_TIER = "city_tier"
COL_DISCOVERY_CHANNEL = "discovery_channel"
COL_FIRST_TOUCHPOINT = "first_touchpoint"
COL_BROWSING_FREQ = "browsing_frequency"
COL_SATISFACTION_RATING = "satisfaction_rating"
COL_RECOMMEND_SCORE = "recommend_score"  # NPS-style 1-10
COL_HAS_PURCHASED = "has_purchased"
COL_REPEAT_BUYER = "repeat_buyer"
COL_LEFT_REVIEW = "left_review"
COL_REFERRED_OTHERS = "referred_others"
COL_PAIN_POINT = "pain_point"
COL_JOURNEY_STAGE = "journey_stage"  # target variable

# ── Column names for the product dataset ──
COL_PRODUCT_ID = "product_id"
COL_CATEGORY_NAME = "category_name"
COL_PRICE_TIER = "price_tier"
COL_AVG_REVIEW_STARS = "avg_review_stars"
COL_PREFERRED_CATEGORY = "preferred_category"  # links survey ↔ product

# ── Journey stages (ordered funnel) ──
STAGE_AWARENESS = "Awareness"
STAGE_CONSIDERATION = "Consideration"
STAGE_PURCHASE = "Purchase"
STAGE_RETENTION = "Retention"
STAGE_ADVOCACY = "Advocacy"

JOURNEY_STAGES_ORDERED = [
    STAGE_AWARENESS,
    STAGE_CONSIDERATION,
    STAGE_PURCHASE,
    STAGE_RETENTION,
    STAGE_ADVOCACY,
]

# ── Categorical value lists ──
AGE_BRACKETS = ["18-24", "25-34", "35-44", "45-54", "55+"]
GENDER_OPTIONS = ["Male", "Female", "Non-binary", "Prefer not to say"]
CITY_TIERS = ["Tier 1", "Tier 2", "Tier 3"]
DISCOVERY_CHANNELS = [
    "Instagram",
    "YouTube",
    "Google Search",
    "Word of Mouth",
    "Facebook Ads",
    "Influencer",
    "Email Campaign",
]
TOUCHPOINTS = [
    "Website",
    "Mobile App",
    "Physical Store",
    "Marketplace (Amazon/Flipkart)",
    "Social Media DM",
]
PRODUCT_CATEGORIES = [
    "T-Shirts",
    "Hoodies",
    "Joggers",
    "Sneakers",
    "Accessories",
    "Backpacks",
    "Boxers",
    "Shirts",
]
PRICE_TIERS = ["Budget", "Mid-range", "Premium"]
PAIN_POINTS = [
    "High prices",
    "Limited sizes",
    "Slow delivery",
    "Poor quality",
    "Bad customer support",
    "Website issues",
    "None",
]

# ── Default parameters ──
DEFAULT_SAMPLE_SIZE = 400
DEFAULT_TEST_RATIO = 0.25
DEFAULT_RANDOM_STATE = 42
