"""Build a curated, zero-PII Softsasi Store Publisher training & evaluation dataset.

Grounded directly in C:\\Users\\softs\\Documents\\Softsasi Store:
- lib/data/services/openai_service.dart (OpenAiService.enhanceDescription & generateLegalPolicy)
- lib/core/constants/app_constants.dart (6 categories, subcategories, platforms, age ratings)
- lib/data/models/app_model.dart (pricingType, currency, systemRequirements, policies, platforms)
- lib/features/profile/profile_page.dart (_LegalAndComplianceSection, _buildBasicDetailsCard)

Outputs standard ChatML JSONL compatible with Unsloth Studio (`messages` field):
- c:\\Users\\softs\\Documents\\Unsloth\\softsasi_store_publisher_train.jsonl (600 rows)
- c:\\Users\\softs\\Documents\\Unsloth\\softsasi_store_publisher_eval.jsonl  (60 rows)
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

SEED = 20261201
RNG = random.Random(SEED)

OUT_DIR = Path(r"c:\Users\softs\Documents\Unsloth")
TRAIN_PATH = OUT_DIR / "softsasi_store_publisher_train.jsonl"
EVAL_PATH = OUT_DIR / "softsasi_store_publisher_eval.jsonl"

TARGET_TRAIN = 600  # 240 enhanceDescription + 360 generateLegalPolicy
TARGET_EVAL = 60    # 24 enhanceDescription + 36 generateLegalPolicy
MAX_ROW_CHARS = 9500  # Safely under max_seq_length=3072

SYSTEM_PROMPT = (
    "You are Softsasi Store AI Publisher, a senior ASO/SEO product copywriter and software "
    "compliance specialist for Softsasi Store (apps, games, websites, assets, themes, plugins). "
    "Follow formatting rules strictly: return ONLY the requested final Markdown text with zero "
    "meta-commentary, zero conversational prefaces, zero markdown code fences (```), and zero "
    "unfilled template placeholders like [...] or {...}."
)

DATES = [
    "December 1, 2026",
    "November 24, 2026",
    "November 15, 2026",
    "October 30, 2026",
    "October 12, 2026",
    "September 18, 2026",
]

PRIVACY_SECTIONS = """- Information We Collect (Personal data, device & hardware specs, telemetry, usage statistics)
- How We Use Information (App operation, bug diagnostics, security, customer support)
- Data Storage, Retention & Security Safeguards
- Third-Party Integrations & Analytics Services
- User Rights & Compliance (GDPR, CCPA, Right to Access & Erasure)
- Children's Privacy
- Policy Revisions & Updates
- Contact Details & Data Controller"""

TERMS_SECTIONS = """- Acceptance & Agreement to Terms
- User License Grant & Permitted Usage Scope
- User Account Obligations & Account Security
- Prohibited Activities & Acceptable Use Policy
- Intellectual Property & Software Ownership
- Disclaimers, "AS IS" Warranty Clause & Limitation of Liability
- Termination & Suspension of Access
- Governing Law & Dispute Resolution
- Amendments & Updates to Terms
- Support & Contact Information"""

COOKIE_SECTIONS = """- What Are Cookies & Browser / Local Storage
- Purpose & Categories of Cookies Used (Strictly Necessary, Preferences, Analytics, Performance)
- Specific Cookies & Telemetry Utilized in the Application
- Third-Party Analytics & Tracking Technologies
- How Users Can Manage, Block, or Delete Cookies
- Policy Updates & Notification
- Contact Details for Privacy Inquiries"""

# ---------------------------------------------------------------------------
# Held-out Studios (strict entity separation between train and validation)
# ---------------------------------------------------------------------------
TRAIN_STUDIOS = [
    {"name": "BengalCraft Digital", "email": "support@bengalcraft.example", "web": "https://bengalcraft.example"},
    {"name": "Padma Appworks", "email": "hello@padmaappworks.example", "web": "https://padmaappworks.example"},
    {"name": "Dhaka Indie Labs", "email": "contact@dhakaindie.example", "web": "https://dhakaindie.example"},
    {"name": "Crescent Softworks", "email": "care@crescentsoft.example", "web": "https://crescentsoft.example"},
    {"name": "Meghna UI Foundry", "email": "team@meghnaui.example", "web": "https://meghnaui.example"},
    {"name": "Barind Game Studio", "email": "players@barindgames.example", "web": "https://barindgames.example"},
    {"name": "Surma Web Builders", "email": "desk@surmaweb.example", "web": "https://surmaweb.example"},
    {"name": "Delta Code Plugins", "email": "plugins@deltacode.example", "web": "https://deltacode.example"},
    {"name": "jamuna Pixel Forge", "email": "assets@jamunapixel.example", "web": "https://jamunapixel.example"},
    {"name": "Softsasi Verified Studio", "email": "publishers@store.softsasi.com", "web": "https://store.softsasi.com"},
]
# Fix capitalization nicely
TRAIN_STUDIOS[8]["name"] = "Jamuna Pixel Forge"

EVAL_STUDIOS = [
    {"name": "Veridian Logic Ltd", "email": "privacy@veridianlogic.example", "web": "https://veridianlogic.example"},
    {"name": "Kornofuli Interactive", "email": "help@kornofuli.example", "web": "https://kornofuli.example"},
    {"name": "Sylhet Cloud Atelier", "email": "info@sylhetcloud.example", "web": "https://sylhetcloud.example"},
    {"name": "Sundarban Extension Co", "email": "support@sundarbanext.example", "web": "https://sundarbanext.example"},
]

# ---------------------------------------------------------------------------
# Rich Synthetic App Catalog across all 6 Store Categories
# Each entry yields realistic Enhance + Privacy + Terms + Cookie variations
# ---------------------------------------------------------------------------
TRAIN_CATALOG: list[dict[str, Any]] = [
    # --- Apps (10) ---
    {
        "title": "HisabKhata Offline POS",
        "category": "Apps",
        "subcategory": "Business",
        "platforms": ["Android", "Windows"],
        "pricing": "Paid (299 BDT one-time)",
        "age_rating": "3+",
        "rough_en": "offline shop billing app, track daily baki due payments, stock alerts, thermal Bluetooth receipt print and pdf invoice export, price 299 BDT one time, works on android and windows without internet",
        "rough_banglish": "Amar dokaner hishab ar baki khata rakhar offline app, thermal printer diye receipt ar pdf bill banano jay, price 299 BDT, Android ar Windows e chole",
        "rough_bn": "দোকানের দৈনিক বিক্রি, বাকির খাতা, স্টক অ্যালার্ট ও থার্মাল রিসিট প্রিন্টের জন্য অফলাইন অ্যাপ, ২৯৯ টাকায় অ্যান্ড্রয়েড ও উইন্ডোজে চলে।",
        "audience": "Retail shopkeepers, pharmacies, grocery owners, and wholesalers across Bangladesh and South Asia",
        "summary": "Offline-first point-of-sale, credit ledger (baki khata), inventory alerts, and thermal/PDF invoicing for Android and Windows.",
        "features": [
            "Track customer credit balances (baki khata) with automatic SMS/WhatsApp due reminders",
            "Print 58mm/80mm Bluetooth thermal receipts or export branded PDF invoices instantly",
            "Receive low-stock threshold alerts and daily profit/loss summaries offline",
            "Sync encrypted SQLite backups optionally across Android tablets and Windows desktops",
        ],
        "benefits": [
            "Eliminates paper ledger mistakes and speeds up customer checkout at the counter",
            "Runs reliably during internet outages with zero monthly subscription fees",
        ],
        "data_collected": "Local ledger entries (SQLite), optional encrypted backup hashes, and basic crash diagnostics without uploading customer phonebooks unless backup is enabled.",
        "draft_note": "Data stays local on device in SQLite. Optional backup uses encrypted upload. Refunds handled within 7 days via PipraPay.",
        "hashtags": ["#SoftsasiStore", "#OfflinePOS", "#BakiKhata", "#RetailSoftware", "#SmallBusinessBD", "#BillingApp"],
    },
    {
        "title": "MedScribe Vault",
        "category": "Apps",
        "subcategory": "Health & Fitness",
        "platforms": ["Android", "Web"],
        "pricing": "Free with Pro add-on ($4.99 USD)",
        "age_rating": "12+",
        "rough_en": "store prescriptions lab pdfs and medicine alarm schedules in AES-256 encrypted phone storage, share time-limited view links with doctors, free tier + 4.99 USD pro",
        "audience": "Patients, family caregivers, and chronic-care households managing multiple prescriptions",
        "summary": "Encrypted personal medical record organizer for prescriptions, diagnostic lab PDFs, and smart pill reminders.",
        "features": [
            "Store lab reports, X-rays, and doctor prescriptions inside local AES-256 encrypted folders",
            "Set recurring morning/noon/night dosage alarms with missed-dose tracking",
            "Generate read-only, expiring consultation links before clinic visits",
            "Organize separate health profiles for parents and children in one dashboard",
        ],
        "benefits": [
            "Prevents lost paper prescriptions right before specialist appointments",
            "Keeps sensitive family medical history private under device-level encryption",
        ],
        "data_collected": "User email for multi-device recovery, encrypted document blobs (unreadable without key), and anonymous notification delivery tokens.",
        "draft_note": "Must emphasize this is a personal organizer, not medical diagnosis advice. Zero sharing with advertisers.",
        "hashtags": ["#SoftsasiStore", "#HealthApp", "#MedicalRecords", "#PrivacyFirst", "#MedicationReminder"],
    },
    {
        "title": "DevDock Clipboard Pro",
        "category": "Apps",
        "subcategory": "Development Tools",
        "platforms": ["Windows"],
        "pricing": "Paid ($9 USD lifetime)",
        "age_rating": "3+",
        "rough_en": "windows clipboard manager for programmers, regex snippet search, auto-masks api keys so secrets never leak during screen sharing, global hotkey ctrl+shift+v, 9 USD lifetime",
        "audience": "Software engineers, DevOps teams, technical educators, and live coding streamers",
        "summary": "Developer-focused Windows clipboard manager with regex search and automatic API-key redaction.",
        "features": [
            "Search unlimited clipboard history instantly using plain text or regex filters",
            "Auto-detect and mask Bearer tokens, AWS keys, and .env secrets before pasting on stream",
            "Pin reusable SQL, Git, and Docker command snippets behind Ctrl+Shift+V",
            "Keep 100% of clipboard history in local disk storage with zero cloud sync",
        ],
        "benefits": [
            "Stops accidental credential leaks during pair programming and client demos",
            "Saves hours each week by keeping frequently used terminal commands one shortcut away",
        ],
        "data_collected": "Zero clipboard contents ever leave the PC; optional license activation key verification via Softsasi Store API and anonymous crash dumps if opted in.",
        "draft_note": "Strictly offline clipboard storage. License verification only sends machine hash.",
        "hashtags": ["#SoftsasiStore", "#WindowsDevTools", "#DeveloperProductivity", "#ClipboardManager", "#CodeTools"],
    },
    {
        "title": "BanglaType Focus Writer",
        "category": "Apps",
        "subcategory": "Productivity",
        "platforms": ["Windows", "Web"],
        "pricing": "Free",
        "age_rating": "3+",
        "rough_en": "distraction free writing studio for Bangla Unicode + phonetic typing + English markdown, live word count goals, exports docx/pdf/md, totally free",
        "rough_banglish": "Bangla Unicode ar Phonetic ekshathe lekhar distraction-free writing tool, DOCX PDF export ache ar purapuri free",
        "rough_bn": "বাংলা ইউনিকোড ও ফোনেটিক টাইপিং সুবিধাসহ ডিস্ট্র্যাকশন-ফ্রি রাইটিং স্টুডিও, যেখানে মার্কডাউন, পিডিএফ ও ডকএক্স এক্সপোর্ট একদম ফ্রি।",
        "audience": "Bilingual writers, journalists, university students, and content creators in Bangladesh and West Bengal",
        "summary": "Distraction-free bilingual Markdown editor with built-in phonetic Bangla input and DOCX/PDF export.",
        "features": [
            "Switch seamlessly between phonetic Bangla transliteration and Bijoy/Unicode layouts",
            "Track daily word-count targets inside a clean full-screen dark or warm paper mode",
            "Export clean typography to Markdown, DOCX, and print-ready PDF with embedded Noto Sans Bengali",
            "Auto-save drafts locally in IndexedDB so work survives accidental tab closes",
        ],
        "benefits": [
            "Removes font-breaking copy-paste hassles between Bangla keyboards and document exporters",
            "Helps authors stay in deep flow without social feeds or formatting clutter",
        ],
        "data_collected": "Local browser storage (IndexedDB/LocalStorage) for drafts and editor preferences; optional anonymous error telemetry.",
        "draft_note": "No account required. Documents stay in browser local storage.",
        "hashtags": ["#SoftsasiStore", "#BanglaWriting", "#MarkdownEditor", "#ProductivityTools", "#BilingualApp"],
    },
    {
        "title": "FinTrack Taka Budgeter",
        "category": "Apps",
        "subcategory": "Finance",
        "platforms": ["Android", "Web"],
        "pricing": "Free with In-App Purchases",
        "age_rating": "3+",
        "rough_en": "personal monthly budget tracker in BDT & USD, split shared mess/roommate bills, custom savings jars, csv export, free with premium dark themes and cloud backup",
        "rough_banglish": "mase mase taka hishab rakhar Android ar Web app, mess er bill bhag kora jay ar savings jar ache, BDT ar USD support kore, free with Pro cloud backup",
        "audience": "Young professionals, university hostel students, and families tracking household cashflow",
        "summary": "Personal finance and shared expense splitter designed for multi-currency BDT/USD monthly budgeting.",
        "features": [
            "Log daily expenses by category in BDT, USD, EUR, or INR with instant conversion summaries",
            "Split shared hostel, flatmate, or group trip expenses with clear settle-up balances",
            "Create visual savings jars for emergency funds, gadgets, or travel goals",
            "Export monthly statements to CSV or unlock cloud sync with optional Pro themes",
        ],
        "benefits": [
            "Shows exactly where monthly income goes before end-of-month surprises",
            "Avoids awkward math when settling group meals and utility bills",
        ],
        "data_collected": "Account email (if cloud backup enabled), manually entered budget transactions, and device locale for currency formatting.",
        "draft_note": "Does not connect directly to bank accounts; all entries are manual or CSV-imported.",
        "hashtags": ["#SoftsasiStore", "#PersonalFinance", "#BudgetApp", "#ExpenseTracker", "#BDTBudget"],
    },
    {
        "title": "BatchPic Studio Compressor",
        "category": "Apps",
        "subcategory": "Photography",
        "platforms": ["Windows", "Android"],
        "pricing": "Paid (150 BDT)",
        "age_rating": "3+",
        "rough_en": "bulk resize convert jpg png webp avif without quality loss, strip gps exif privacy tags before uploading online, batch watermark logo stamp, 150 BDT",
        "audience": "E-commerce sellers, bloggers, photographers, and web developers preparing fast images",
        "summary": "Batch image compressor, WebP/AVIF converter, EXIF privacy scrubber, and watermark tool for Windows & Android.",
        "features": [
            "Compress and convert hundreds of JPG/PNG photos to crisp WebP or AVIF in seconds",
            "Automatically strip camera GPS coordinates and EXIF metadata before web publishing",
            "Apply custom corner logos or semi-transparent text watermarks across entire folders",
            "Resize photos to preset e-commerce store and social media dimensions offline",
        ],
        "benefits": [
            "Cuts website and storefront page load times dramatically while keeping sharp visuals",
            "Protects creator location privacy by scrubbing hidden photo metadata",
        ],
        "data_collected": "Zero image uploads — all compression and EXIF stripping run locally on CPU. Order verification only stores Softsasi receipt token.",
        "draft_note": "100% local image processing. We never see user photos.",
        "hashtags": ["#SoftsasiStore", "#ImageCompressor", "#WebPConverter", "#PrivacyTools", "#EcommercePhotography"],
    },
    {
        "title": "ClassGrid Attendance",
        "category": "Apps",
        "subcategory": "Education",
        "platforms": ["Android", "Web"],
        "pricing": "Free",
        "age_rating": "3+",
        "rough_en": "qr code & one tap roll call for coaching centers and university tutorials, automatic parent sms/email summary template, monthly excel percentage sheet, free",
        "rough_banglish": "coaching ar college class er hajira neyar QR app, Android ar Web e chole, monthly percentage excel sheet automatic ber hoy, ekdom free",
        "rough_bn": "কোচিং সেন্টার ও বিশ্ববিদ্যালয়ের ক্লাসের হাজিরা নেওয়ার কিউআর ও ওয়ান-ট্যাপ অ্যান্ড্রয়েড ও ওয়েব অ্যাপ, অটোমেটিক পার্সেন্টেজ এক্সেল শিট তৈরি হয়, একদম ফ্রি।",
        "audience": "School teachers, university instructors, private tutors, and coaching batch coordinators",
        "summary": "Fast one-tap and QR roll-call manager with automated attendance percentage sheets for educators.",
        "features": [
            "Take class attendance in under 20 seconds via swipe roll call or student QR badges",
            "Export monthly percentage rosters cleanly formatted for Excel and administrative grading",
            "Draft absentee follow-up summary messages for guardians with one tap",
            "Manage multiple sections, lab batches, and semester calendars from web or mobile",
        ],
        "benefits": [
            "Reclaims teaching minutes lost calling paper attendance sheets in large halls",
            "Eliminates end-of-semester manual percentage calculation errors",
        ],
        "data_collected": "Instructor account email, student roster names/roll IDs entered by the educator, and timestamped attendance logs.",
        "draft_note": "Schools/teachers remain data controllers of student rosters. Data is deleted upon account deletion.",
        "hashtags": ["#SoftsasiStore", "#EdTech", "#TeacherTools", "#AttendanceApp", "#ClassroomManagement"],
    },
    {
        "title": "NetPulse Local Monitor",
        "category": "Apps",
        "subcategory": "Utilities",
        "platforms": ["Windows"],
        "pricing": "Paid ($6 USD)",
        "age_rating": "3+",
        "rough_en": "lightweight windows system tray ping, isp packet loss graph, wifi channel analyzer, dns latency benchmarker (cloudflare/google/quad9), 6 usd",
        "audience": "Network technicians, remote workers, competitive gamers, and ISP troubleshooters",
        "summary": "Real-time Windows tray utility for monitoring ping jitter, packet loss, Wi-Fi channels, and DNS speed.",
        "features": [
            "Display live latency and packet-loss sparklines directly in the Windows taskbar tray",
            "Benchmark Cloudflare, Google, Quad9, and custom DNS resolvers side by side",
            "Inspect overlapping 2.4 GHz / 5 GHz Wi-Fi channels to pick cleaner router frequencies",
            "Export timestamped outage CSV logs to prove ISP throttling or instability",
        ],
        "benefits": [
            "Pinpoints whether lag comes from local Wi-Fi interference, DNS, or upstream ISP drops",
            "Uses minimal RAM so it can monitor connections silently all day",
        ],
        "data_collected": "Locally logged ICMP ping and DNS timing metrics; license check transmits only activation hash.",
        "draft_note": "No packet payload inspection; only measures ICMP round-trip and DNS lookup timings.",
        "hashtags": ["#SoftsasiStore", "#NetworkMonitor", "#WindowsUtilities", "#PingTracker", "#ITTools"],
    },

    # --- Games (8) ---
    {
        "title": "Sky Math Quest Aviation",
        "category": "Games",
        "subcategory": "Educational",
        "platforms": ["Android", "Web"],
        "pricing": "Free",
        "age_rating": "3+",
        "rough_en": "kids educational airplane game where solving quick addition multiplication boosts altitude and dodges storm clouds, safe for 3+ ages, zero ads, works offline",
        "audience": "Children aged 6–12, parents seeking safe screen time, and primary school teachers",
        "summary": "Kid-safe aviation arcade game combining mental math challenges with cloud-dodging flight stages.",
        "features": [
            "Answer adaptive addition, subtraction, and multiplication prompts mid-flight to boost speed",
            "Unlock colorful propeller planes and coastal weather stages cleanly with stars earned in-game",
            "Play completely offline with zero third-party ad networks or surprise microtransactions",
            "Adjust grade difficulty tiers from beginner counting to fast mixed arithmetic",
        ],
        "benefits": [
            "Turns daily multiplication drills into an exciting arcade challenge kids genuinely enjoy",
            "Gives parents peace of mind with COPPA-friendly zero-ad offline gameplay",
        ],
        "data_collected": "Zero personal data, zero behavioral tracking, and zero third-party ad SDKs; high scores stay purely in local storage.",
        "draft_note": "Kids 3+ app. Must strictly follow children privacy with no ad tracking or personal collection.",
        "hashtags": ["#SoftsasiStore", "#EducationalGames", "#KidsMath", "#KidSafeGaming", "#OfflineGame"],
    },
    {
        "title": "Rickshaw Rush Dhaka",
        "category": "Games",
        "subcategory": "Arcade",
        "platforms": ["Android", "Windows"],
        "pricing": "Free with Optional Skins",
        "age_rating": "7+",
        "rough_en": "colorful endless arcade racer set on vibrant street alleys, weave past buses tea stalls rain puddles, collect coins to upgrade custom painted rickshaws, android + windows",
        "rough_banglish": "Dhaka rasta niye colorful arcade game, bus chayer dokan katiye rickshaw chalano, paint upgrade kora jay, Android ar PC te khela jay",
        "audience": "Casual mobile/PC arcade fans and gamers looking for vibrant South Asian street themes",
        "summary": "Fast-paced endless street arcade game featuring customizable painted rickshaws and monsoon stages.",
        "features": [
            "Swipe or use keyboard lanes to dodge buses, speed bumps, and sudden monsoon puddles",
            "Collect brass bells and coins to customize hand-painted hood art and LED rims",
            "Compete on local time-trial circuits across dawn, rush hour, and neon night modes",
            "Play offline anywhere with optional cosmetic skin packs on Android and Windows",
        ],
        "benefits": [
            "Delivers quick 2-minute arcade thrills with unmistakable local cultural flair",
            "Supports both touch swipes and crisp desktop keyboard controls",
        ],
        "data_collected": "Nickname leaderboard handle (if opted in), local unlock state, and anonymized crash logs.",
        "draft_note": "Singleplayer works offline. Leaderboard requires alias only, no phone numbers.",
        "hashtags": ["#SoftsasiStore", "#ArcadeGame", "#IndieGame", "#AndroidGaming", "#SouthAsianGames"],
    },
    {
        "title": "HexaCircuit Logic",
        "category": "Games",
        "subcategory": "Puzzle",
        "platforms": ["Android", "Web", "Windows"],
        "pricing": "Paid ($2.99 USD)",
        "age_rating": "3+",
        "rough_en": "minimalist hexagonal circuit routing puzzle with 180 handcrafted levels, logic gates, ambient synth soundtrack, colorblind friendly mode, no timers, $2.99",
        "audience": "Puzzle enthusiasts, computer science students, and fans of calm ambient brain teasers",
        "summary": "Calm minimalist logic puzzle game with 180 handcrafted hexagonal circuit levels and colorblind support.",
        "features": [
            "Rotate and connect 180 progressive logic levels introducing AND, XOR, and splitter nodes",
            "Enjoy stress-free untimed gameplay paired with soft procedural ambient synth audio",
            "Enable built-in geometric symbol overlays for full colorblind accessibility",
            "Continue progress seamlessly across Android, Web, and Windows desktop",
        ],
        "benefits": [
            "Sharpens Boolean and spatial reasoning without countdown timers or energy bars",
            "Offers clean, focused puzzle sessions during commutes or study breaks",
        ],
        "data_collected": "Level progression saves locally and optionally syncs via Firebase Auth user UID for cross-device resume.",
        "draft_note": "One-time purchase with zero lootboxes or ads.",
        "hashtags": ["#SoftsasiStore", "#PuzzleGame", "#LogicPuzzles", "#MinimalistGame", "#BrainTeaser"],
    },
    {
        "title": "Sundarban Bastion TD",
        "category": "Games",
        "subcategory": "Strategy",
        "platforms": ["Windows", "Android"],
        "pricing": "Paid (350 BDT)",
        "age_rating": "12+",
        "rough_en": "tactical river defense strategy game set in mangrove islands, place tidal watchtowers manage mudbarricades weather shifts affect boat paths, 20 campaign maps, Windows and Android, 350 bdt",
        "audience": "Tower-defense tacticians and indie strategy players who enjoy environmental mechanics",
        "summary": "Mangrove river defense strategy game with dynamic tide mechanics across 20 campaign islands.",
        "features": [
            "Command 20 handcrafted river delta maps where rising tides alter enemy boat lanes dynamically",
            "Build and upgrade modular bamboo watchtowers, signal beacons, and supply barges",
            "Adapt tactics to monsoon fog, shifting sandbars, and multi-wave boss barges",
            "Play full campaign offline with crisp 60 FPS performance on Windows and Android",
        ],
        "benefits": [
            "Rewards real environmental planning instead of repetitive single-path tower spam",
            "Delivers a complete premium campaign with no pay-to-win gems",
        ],
        "data_collected": "Local campaign save slots and basic GPU/crash diagnostics if enabled by player.",
        "draft_note": "Full offline single-player title; telemetry can be toggled off in Settings.",
        "hashtags": ["#SoftsasiStore", "#StrategyGame", "#TowerDefense", "#PCGaming", "#IndieStrategy"],
    },

    # --- Websites (6) ---
    {
        "title": "NexusSaaS Launchpad",
        "category": "Websites",
        "subcategory": "SaaS",
        "platforms": ["Web"],
        "pricing": "Paid ($29 USD)",
        "age_rating": "3+",
        "rough_en": "complete Next.js + Tailwind SaaS Web marketing site & pricing portal, interactive ROI slider, SEO JSON-LD, dark/light toggle, blog MDX, PipraPay/Stripe webhook starter, $29",
        "audience": "SaaS founders, indie hackers, and web agencies launching software products fast",
        "summary": "Production-ready SaaS marketing website template featuring interactive pricing, MDX blog, and JSON-LD SEO.",
        "features": [
            "Launch faster with prebuilt hero, comparison matrix, FAQ accordion, and interactive ROI slider",
            "Ship rich Technical SEO out of the box with Open Graph tags, sitemap generator, and JSON-LD",
            "Publish changelogs and documentation cleanly via built-in MDX content collections",
            "Accept local or global signups with Stripe and PipraPay checkout hook templates",
        ],
        "benefits": [
            "Saves weeks of frontend boilerplate when taking a new SaaS product to market",
            "Boosts organic search indexing and demo bookings with conversion-tested layouts",
        ],
        "data_collected": "Static/SSR marketing site template collecting visitor analytics only if the deployer configures GA4/Plausible, plus contact form submissions.",
        "draft_note": "Deployers control their own analytics keys and privacy disclosures once hosted.",
        "hashtags": ["#SoftsasiStore", "#SaaSTemplate", "#NextJS", "#WebTemplates", "#LandingPage"],
    },
    {
        "title": "DokanFlow Storefront Kit",
        "category": "Websites",
        "subcategory": "E-commerce",
        "platforms": ["Web"],
        "pricing": "Paid (2,500 BDT)",
        "age_rating": "3+",
        "rough_en": "fast mobile-first e-commerce website template for fashion and electronics shops, instant cart drawer, bKash/Nagad/PipraPay order page layout, bengali & english switcher, 2500 bdt",
        "rough_banglish": "fashion ar electronics dokaner jonno mobile friendly ecommerce website template, cart drawer ar PipraPay checkout ache, Bangla English duitai ache",
        "rough_bn": "ফ্যাশন ও ইলেকট্রনিক্স দোকানের জন্য মোবাইল-ফার্স্ট ই-কমার্স ওয়েবসাইট টেমপ্লেট, বাংলা ও ইংরেজি সুইচার এবং সহজ চেকআউট পেজসহ।",
        "audience": "D2C retail brands, F-commerce sellers graduating to websites, and regional web agencies",
        "summary": "Mobile-first bilingual e-commerce storefront template tailored for local checkout workflows.",
        "features": [
            "Browse products smoothly with slide-out cart drawer, variant swatches, and instant search",
            "Switch storefront UI seamlessly between English and Bengali labels",
            "Integrate local checkout confirmation flows designed for PipraPay and mobile wallets",
            "Achieve fast mobile page loads with lazy-loaded product galleries and clean semantic HTML",
        ],
        "benefits": [
            "Helps Facebook-first sellers launch a trustworthy standalone e-commerce brand in a weekend",
            "Reduces mobile cart abandonment with streamlined one-page checkout forms",
        ],
        "data_collected": "Browser cart preferences in LocalStorage plus order checkout name, shipping address, and phone number submitted by shoppers to the store owner.",
        "draft_note": "Cookie consent banner included for cart session cookies and checkout state.",
        "hashtags": ["#SoftsasiStore", "#EcommerceWebsite", "#D2CStorefront", "#WebDesignBD", "#OnlineShop"],
    },
    {
        "title": "PulseMetrics Admin Portal",
        "category": "Websites",
        "subcategory": "Dashboards",
        "platforms": ["Web"],
        "pricing": "Paid ($19 USD)",
        "age_rating": "3+",
        "rough_en": "responsive analytics & CRM web portal UI, SVG charts, sortable data tables, invoice preview modal, keyboard command palette Ctrl+K, pure HTML/CSS/JS + Tailwind, $19",
        "audience": "Frontend developers, ERP builders, and internal ops teams building web portals",
        "summary": "Clean dark/light analytics dashboard website template with SVG charts, tables, and command palette.",
        "features": [
            "Visualize revenue, retention, and ticket queues using dependency-free responsive SVG charts",
            "Navigate views quickly via built-in Ctrl+K command palette and collapsible sidebar",
            "Filter and paginate sortable tables with instant CSV export hooks",
            "Drop straight into Laravel, Django, Node, or static hosting without heavy build steps",
        ],
        "benefits": [
            "Delivers an executive-grade internal admin UI without bloated JS bundle overhead",
            "Accelerates client SaaS and ERP portal delivery timelines",
        ],
        "data_collected": "Session cookies for dashboard theme/sidebar state and authenticated admin API logs configured by deployer.",
        "draft_note": "Stores UI dark-mode preference in LocalStorage only.",
        "hashtags": ["#SoftsasiStore", "#AdminDashboard", "#WebPortal", "#TailwindUI", "#SaaSUX"],
    },

    # --- Assets (6) ---
    {
        "title": "FinTech & ERP Vector Icon Set",
        "category": "Assets",
        "subcategory": "Icons",
        "platforms": ["Web", "Android", "Windows"],
        "pricing": "Paid ($8 USD)",
        "age_rating": "3+",
        "rough_en": "420 crisp 24px grid SVG + Figma icons for accounting invoices pos logistics tax bank wallets for Web, Android, and Windows apps, dual-tone + outline styles, MIT/commercial license, 8 USD",
        "rough_banglish": "Web Android Windows er jonno 420 ta SVG ar Figma icon pack accounting POS logistics invoice software er jonno, dual tone ar outline ache, 8 USD",
        "audience": "UI/UX designers, Flutter/React developers, and enterprise SaaS teams",
        "summary": "420 pixel-aligned SVG and Figma icons tailored for FinTech, POS, invoicing, and ERP apps.",
        "features": [
            "Get 420 icons across outline and dual-tone styles aligned on a strict 24×24px 2px stroke grid",
            "Includes specialized accounting, VAT/tax, freight shipping, QR wallet, and inventory metaphors",
            "Download clean optimized SVG sprites, React components, and organized Figma variants",
            "Use freely across unlimited personal and client commercial applications",
        ],
        "benefits": [
            "Replaces mismatched generic icon packs with cohesive enterprise financial visuals",
            "Cuts asset prep time with ready-to-paste SVG and component exports",
        ],
        "data_collected": "Digital download asset pack only — collects zero runtime user data; purchase record processed via Softsasi Store checkout.",
        "draft_note": "Static SVG/Figma files. Commercial use allowed per single seat.",
        "hashtags": ["#SoftsasiStore", "#SVGIcons", "#FinTechUI", "#DesignAssets", "#UIResources"],
    },
    {
        "title": "Isometric Indie Game Tileset",
        "category": "Assets",
        "subcategory": "Graphics",
        "platforms": ["Windows", "Android", "Web"],
        "pricing": "Paid (450 BDT)",
        "age_rating": "3+",
        "rough_en": "hand-drawn isometric village & bazaar 2D sprite pack, 160 PNG tiles + Aseprite source + Godot/Unity sliced sheets, rooftops boats trees lanterns, 450 BDT",
        "audience": "2D indie game developers using Godot, Unity, Phaser, or RPG Maker",
        "summary": "Hand-crafted isometric town and river bazaar 2D tileset with sliced sprite sheets and Aseprite source.",
        "features": [
            "Build vibrant maps with 160 modular PNG isometric tiles covering stalls, rooftops, docks, and foliage",
            "Import pre-sliced sprite sheets directly into Godot 4, Unity 2D, and WebGL engines",
            "Customize palettes easily using included layered Aseprite source files",
            "Add day-to-dusk atmosphere with separate glowing lantern and shadow overlay layers",
        ],
        "benefits": [
            "Lets solo developers prototype rich isometric worlds in hours instead of weeks of pixel art",
            "Maintains consistent lighting angles and grid perspective across every prop",
        ],
        "data_collected": "Offline PNG/Aseprite graphic archive; zero telemetry inside the downloadable asset pack.",
        "draft_note": "Royalty-free commercial game use included. No redistribution as standalone asset packs.",
        "hashtags": ["#SoftsasiStore", "#GameAssets", "#2DTileset", "#GodotEngine", "#IndieGameDev"],
    },
    {
        "title": "UIFlow Glass Kit for Mobile",
        "category": "Assets",
        "subcategory": "UI Templates",
        "platforms": ["Android", "Web"],
        "pricing": "Free",
        "age_rating": "3+",
        "rough_en": "32 clean Figma mobile app screen templates for wallet onboarding food delivery booking & chat, auto-layout tokens, free community download",
        "audience": "Mobile product designers, startups pitching MVPs, and design students",
        "summary": "Free 32-screen Figma mobile UI kit with auto-layout tokens for onboarding, fintech, and ordering flows.",
        "features": [
            "Explore 32 responsive mobile frames covering auth, wallet cards, cart checkout, and chat",
            "Customize typography and colors globally via Figma Variables and Auto-Layout 5.0",
            "Inspect consistent 8pt spacing, touch targets, and dark/light contrast tokens",
            "Download and remix freely for commercial client pitches and MVPs",
        ],
        "benefits": [
            "Speeds up early client wireframing and stakeholder UI reviews",
            "Helps junior designers learn clean auto-layout component architecture",
        ],
        "data_collected": "Downloadable `.fig` file package containing no tracking code; Softsasi Store logs download counts anonymously.",
        "draft_note": "Free for commercial and personal design projects.",
        "hashtags": ["#SoftsasiStore", "#FigmaUIKit", "#MobileDesign", "#FreeDesignAssets", "#UXTemplates"],
    },

    # --- Themes (5) ---
    {
        "title": "CobaltSlate Flutter ERP Theme",
        "category": "Themes",
        "subcategory": "Flutter",
        "platforms": ["Android", "Windows", "Web"],
        "pricing": "Paid ($15 USD)",
        "age_rating": "3+",
        "rough_en": "production Flutter Material 3 ThemeData + adaptive scaffold package, dark slate + cobalt blue palette, custom data table, chart cards, responsive sidebar/bottom nav, $15",
        "audience": "Flutter developers building cross-platform SaaS, POS, and enterprise admin apps",
        "summary": "Cross-platform Flutter Material 3 ThemeData and responsive admin scaffold package for Web, Windows & Android.",
        "features": [
            "Drop in complete Light and Dark ThemeData extensions with typography and spacing scales",
            "Adapt automatically between desktop persistent sidebars and mobile bottom navigation bars",
            "Style KPI cards, badges, search drawers, and scrollable tables consistently out of the box",
            "Compile cleanly on Flutter Web, Android, and Windows with null-safe Dart code",
        ],
        "benefits": [
            "Gives internal business Flutter apps a cohesive SaaS look from day one",
            "Saves dozens of hours wrestling with responsive breakpoints and theme overrides",
        ],
        "data_collected": "Local Dart theme source files with zero built-in analytics or external network calls.",
        "draft_note": "Source code license grants single-team commercial app deployment.",
        "hashtags": ["#SoftsasiStore", "#FlutterTheme", "#Material3", "#FlutterDev", "#AdminUI"],
    },
    {
        "title": "DevDocs Astro Tailwind Theme",
        "category": "Themes",
        "subcategory": "Tailwind",
        "platforms": ["Web"],
        "pricing": "Paid ($12 USD)",
        "age_rating": "3+",
        "rough_en": "clean API documentation & model card portal theme built with Tailwind CSS, copy code blocks, dark mode, search modal, llms.txt ready, $12",
        "audience": "AI startups, SDK maintainers, and SaaS teams publishing developer documentation",
        "summary": "Fast developer documentation Tailwind theme featuring copyable code tabs, instant search, and llms.txt support.",
        "features": [
            "Organize guides, REST references, and changelogs with sticky sidebars and table of contents",
            "Render syntax-highlighted API snippets with language tabs and one-click copy buttons",
            "Include automated `llms.txt` and Open Graph SEO metadata templates for AI discoverability",
            "Ship zero-bloat static HTML/CSS achieving 99+ Lighthouse performance scores",
        ],
        "benefits": [
            "Helps developers understand and integrate your APIs or AI models in minutes",
            "Improves search and AI-crawler visibility for technical product docs",
        ],
        "data_collected": "Client-side search index runs purely in browser memory; dark/light mode state saved via LocalStorage.",
        "draft_note": "Uses localStorage strictly for theme preference and sidebar collapse state.",
        "hashtags": ["#SoftsasiStore", "#TailwindTheme", "#DeveloperDocs", "#StaticSite", "#WebTheme"],
    },
    {
        "title": "Midnight Cobalt VS Code Theme",
        "category": "Themes",
        "subcategory": "IDE Themes",
        "platforms": ["Windows", "Web"],
        "pricing": "Free",
        "age_rating": "3+",
        "rough_en": "low-eyestrain dark cobalt editor theme crafted for long coding nights, distinct Dart Python TS syntax contrast, italicized comments, totally free",
        "audience": "Developers working in VS Code, Cursor, or VSCodium across long coding sessions",
        "summary": "High-readability dark cobalt VS Code theme tuned for reduced eye fatigue across Dart, Python, and TypeScript.",
        "features": [
            "Distinguish functions, types, strings, and warnings clearly with balanced WCAG-friendly contrast",
            "Enjoy muted deep-navy panels that eliminate harsh glare during late-night debugging",
            "Styled terminal ANSI colors and bracket pair guides matching the editor palette",
            "Zero background extension scripts — pure JSON color token pack",
        ],
        "benefits": [
            "Reduces visual strain without muddy washed-out syntax tokens",
            "Makes nested JSON, JSX, and Dart widget trees quick to scan",
        ],
        "data_collected": "Declarative color theme JSON only — executes zero code and collects zero telemetry.",
        "draft_note": "Pure color JSON theme; zero permissions required.",
        "hashtags": ["#SoftsasiStore", "#VSCodeTheme", "#DarkTheme", "#CodingSetup", "#DevTools"],
    },

    # --- Plugins (5) ---
    {
        "title": "PipraPay Woo Gateway Pro",
        "category": "Plugins",
        "subcategory": "WordPress Plugins",
        "platforms": ["Web"],
        "pricing": "Paid (990 BDT)",
        "age_rating": "3+",
        "rough_en": "WordPress WooCommerce payment plugin for PipraPay API, automatic webhook verification, one-click refund sync from WP admin, order status auto-complete, 990 BDT",
        "rough_banglish": "WordPress WooCommerce site e PipraPay diye payment neyar plugin, webhook automatic verify kore ar WP admin thekei refund deya jay, 990 BDT",
        "audience": "WordPress store owners, Bangladesh WooCommerce developers, and digital product sellers",
        "summary": "Official-grade WooCommerce checkout and automated webhook/refund plugin for PipraPay.",
        "features": [
            "Accept local mobile wallet and card checkouts seamlessly through PipraPay hosted redirect",
            "Verify payment callbacks automatically via signed webhooks before marking orders completed",
            "Trigger partial or full PipraPay refunds straight from the WooCommerce Order screen",
            "Support sandbox testing mode and detailed debug logs for rapid agency setup",
        ],
        "benefits": [
            "Eliminates manual transaction ID checking on WordPress e-commerce stores",
            "Prevents fake order confirmations with strict server-side verification calls",
        ],
        "data_collected": "Transmits order ID, total amount, currency, and customer billing email strictly to the configured PipraPay merchant gateway during checkout.",
        "draft_note": "Plugin runs on merchant's WordPress server; API keys stored encrypted in WP options.",
        "hashtags": ["#SoftsasiStore", "#WordPressPlugin", "#WooCommerce", "#PipraPay", "#PaymentGateway"],
    },
    {
        "title": "JSON Schema Peek Extension",
        "category": "Plugins",
        "subcategory": "Browser Extensions",
        "platforms": ["Web"],
        "pricing": "Free",
        "age_rating": "3+",
        "rough_en": "Chrome & Edge extension that detects JSON-LD SEO schema, Open Graph cards, and robots/llms.txt on any webpage in one popup click, export report JSON, free",
        "audience": "SEO specialists, web developers, and growth engineers auditing site metadata",
        "summary": "One-click browser extension to inspect JSON-LD structured data, Open Graph tags, and llms.txt.",
        "features": [
            "Parse and validate JSON-LD Schema.org blocks cleanly in a collapsible tree viewer",
            "Preview Facebook/LinkedIn Open Graph and Twitter card tags without leaving the tab",
            "Auto-detect `/robots.txt`, `/sitemap.xml`, and `/llms.txt` availability in one badge",
            "Export technical SEO audit snapshots to JSON completely offline in browser",
        ],
        "benefits": [
            "Replaces opening multiple online validator tabs during technical SEO audits",
            "Catches broken meta descriptions and missing structured markup before deployment",
        ],
        "data_collected": "Inspects only the active tab's DOM on user click; sends zero browsing history to external servers.",
        "draft_note": "Uses activeTab permission only on click. No background tracking.",
        "hashtags": ["#SoftsasiStore", "#BrowserExtension", "#TechnicalSEO", "#SchemaMarkup", "#WebDevTools"],
    },
    {
        "title": "Flutter Asset Barrel Gen",
        "category": "Plugins",
        "subcategory": "VS Code Extensions",
        "platforms": ["Windows", "Web"],
        "pricing": "Free",
        "age_rating": "3+",
        "rough_en": "VS Code extension that watches pubspec.yaml assets folders and auto-generates strongly typed Dart asset constants class with hover image preview, free",
        "audience": "Flutter mobile and web developers maintaining asset-heavy projects",
        "summary": "VS Code extension that auto-generates type-safe Dart asset classes from pubspec.yaml with image hover previews.",
        "features": [
            "Watch `assets/` directories and update a clean `AppAssets` Dart class automatically on save",
            "Preview PNG, JPG, and SVG thumbnails right inside editor tooltips on hover",
            "Flag unused asset files cluttering app bundle size before release builds",
            "Configure custom class names and ignore patterns per workspace in `.vscode/settings.json`",
        ],
        "benefits": [
            "Eliminates runtime broken image typos in Flutter string asset paths",
            "Helps trim APK and Flutter Web bundle sizes by spotting orphaned assets",
        ],
        "data_collected": "Runs locally inside VS Code Extension Host on workspace files; collects zero telemetry or code snippets.",
        "draft_note": "100% local workspace analyzer; zero network permissions used.",
        "hashtags": ["#SoftsasiStore", "#VSCodeExtension", "#FlutterDev", "#DartLang", "#DeveloperTools"],
    },
]

# Held-out Evaluation Catalog (ZERO overlap on app names, studios, domains)
EVAL_CATALOG: list[dict[str, Any]] = [
    {
        "title": "BazarStock Ledger Lite",
        "category": "Apps",
        "subcategory": "Business",
        "platforms": ["Android", "Windows"],
        "pricing": "Paid (199 BDT)",
        "age_rating": "3+",
        "rough_en": "simple wholesaler warehouse stock-in stock-out tracker, expiry batch alerts for groceries/cosmetics, printable barcode labels, works offline, 199 BDT",
        "rough_banglish": "Wholesaler godown er stock-in stock-out ar expiry date track korar Android o Windows offline software, barcode print hoy, 199 BDT",
        "audience": "Small distributors, wholesale depots, and grocery warehouse managers",
        "summary": "Offline warehouse batch-stock and expiry tracking software with printable barcode labels for Android and Windows.",
        "features": [
            "Log incoming supplier batches with expiry dates and instant low-stock warnings",
            "Print adhesive barcode shelf labels directly via USB or Bluetooth label printers",
            "Generate monthly warehouse valuation and fast-moving SKU reports offline",
            "Support quick barcode scanning using phone cameras without external hardware",
        ],
        "benefits": [
            "Cuts dead-stock spoilage by alerting teams weeks before batch expiry",
            "Replaces error-prone spreadsheet stock counts with fast scan-based audits",
        ],
        "data_collected": "Local SQLite inventory logs stored on device; no cloud telemetry unless optional export is invoked by user.",
        "draft_note": "Data stays local on user hardware. One-time license purchase via PipraPay.",
        "hashtags": ["#SoftsasiStore", "#InventoryApp", "#WarehouseTech", "#OfflineSoftware", "#RetailOps"],
    },
    {
        "title": "Orbital Drift Tactics",
        "category": "Games",
        "subcategory": "Strategy",
        "platforms": ["Windows", "Web"],
        "pricing": "Paid ($4.99 USD)",
        "age_rating": "7+",
        "rough_en": "turn based zero-gravity spaceship puzzle tactics, use thruster momentum and gravity wells around moons, 45 skirmish sectors, windows + web, $4.99",
        "audience": "Turn-based strategy players and sci-fi tactics puzzle fans",
        "summary": "Turn-based orbital momentum tactics game spanning 45 gravity-well skirmish sectors.",
        "features": [
            "Plan kinetic slingshots around moons where ship inertia carries across turns",
            "Outsmart AI squadrons across 45 escalating asteroid and relay-station missions",
            "Preview projected trajectory arcs before committing thruster fuel each round",
            "Run smoothly at 60 FPS inside modern browsers or standalone Windows builds",
        ],
        "benefits": [
            "Combines accessible turn-based pacing with rewarding physics choreography",
            "Runs cleanly even on modest laptops without heavy GPU requirements",
        ],
        "data_collected": "Local mission unlock saves and browser LocalStorage preferences; no behavioral tracking.",
        "draft_note": "Singleplayer campaign only; stores progress locally.",
        "hashtags": ["#SoftsasiStore", "#TacticsGame", "#SciFiStrategy", "#IndieGames", "#TurnBased"],
    },
    {
        "title": "ClinicCare Appointment Web",
        "category": "Websites",
        "subcategory": "Corporate",
        "platforms": ["Web"],
        "pricing": "Paid ($24 USD)",
        "age_rating": "3+",
        "rough_en": "modern doctor clinic & diagnostic portal website, department directory, slot booking UI, bilingual english/bengali labels, mobile sticky call button, $24",
        "audience": "Medical clinics, dental practices, and web agencies serving healthcare clients",
        "summary": "Bilingual healthcare clinic and appointment booking website template with doctor directory and mobile call CTA.",
        "features": [
            "Showcase specialist doctors with visiting hours, chambers, and department filters",
            "Capture patient appointment slot requests cleanly via responsive booking forms",
            "Switch headings seamlessly between English and Bengali patient interfaces",
            "Convert mobile visitors via a sticky call & WhatsApp consultation action bar",
        ],
        "benefits": [
            "Gives local clinics a credible web presence that turns searches into booked visits",
            "Accessible typography and high-contrast layouts easy for patients of all ages",
        ],
        "data_collected": "Appointment inquiry fields (patient name, phone, preferred slot) submitted by visitors directly to the clinic deployer's backend.",
        "draft_note": "Template deployer must supply their clinic privacy notice for patient inquiry forms.",
        "hashtags": ["#SoftsasiStore", "#HealthcareWeb", "#ClinicWebsite", "#WebTemplates", "#BookingUI"],
    },
    {
        "title": "Figma DesignToken Syncer",
        "category": "Plugins",
        "subcategory": "Figma Plugins",
        "platforms": ["Web"],
        "pricing": "Free",
        "age_rating": "3+",
        "rough_en": "Figma plugin exporting local color & spacing variables straight to Tailwind v4 CSS @theme or Flutter ThemeExtension Dart file in one click, free",
        "audience": "Design systems engineers and UI teams bridging Figma and frontend code",
        "summary": "Free Figma plugin exporting color, radius, and typography variables straight into Tailwind CSS or Flutter Dart.",
        "features": [
            "Read Figma local Variable collections and map modes into light/dark CSS `@theme` blocks",
            "Export matching Flutter `ThemeExtension` Dart boilerplate with type-safe color tokens",
            "Copy clean code snippets or download `.css` / `.dart` files directly from the plugin modal",
            "Execute 100% locally inside Figma's sandbox without external API servers",
        ],
        "benefits": [
            "Eliminates manual hex-code copy-paste drift between designers and developers",
            "Accelerates design system handoffs for multi-platform Flutter and Tailwind teams",
        ],
        "data_collected": "Reads open Figma document variable metadata purely in memory; transmits zero design data over the network.",
        "draft_note": "Runs locally inside Figma sandbox with zero external calls.",
        "hashtags": ["#SoftsasiStore", "#FigmaPlugin", "#DesignTokens", "#TailwindCSS", "#FlutterDev"],
    },
    {
        "title": "SoundScape UI Micro-FX",
        "category": "Assets",
        "subcategory": "Audio",
        "platforms": ["Android", "Windows", "Web"],
        "pricing": "Paid ($5 USD)",
        "age_rating": "3+",
        "rough_en": "90 crisp minimal UI clicks notifications payment success chimes modal pops in lossless WAV + OGG for mobile apps and web SaaS, $5",
        "audience": "Mobile app developers, web product builders, and indie game sound designers",
        "summary": "90 minimal, soft UI sound effects (clicks, chimes, payment confirms) in WAV and web-ready OGG.",
        "features": [
            "Integrate 90 mastered tactile clicks, toggles, error buzzes, and checkout chimes cleanly",
            "Includes both 48 kHz lossless WAV masters and lightweight compressed OGG/WebM clips",
            "Subtle normalized volume levels (-14 LUFS) so chimes never startle users",
            "Royalty-free commercial license for unlimited apps, games, and SaaS dashboards",
        ],
        "benefits": [
            "Adds polished tactile feedback that elevates perceived app quality",
            "Ready to drop directly into Flutter, React, Unity, or native mobile projects",
        ],
        "data_collected": "Downloadable static WAV/OGG audio files containing zero code or tracking.",
        "draft_note": "Royalty-free digital sound asset bundle.",
        "hashtags": ["#SoftsasiStore", "#UISoundEffects", "#AppAudio", "#GameAudio", "#DigitalAssets"],
    },
    {
        "title": "StoreFront Clean WP Theme",
        "category": "Themes",
        "subcategory": "WordPress",
        "platforms": ["Web"],
        "pricing": "Paid ($19 USD)",
        "age_rating": "3+",
        "rough_en": "fast block-based WordPress portfolio & digital shop theme, zero jQuery bloat, WooCommerce ready, accessible header skip links, Core Web Vitals green, $19",
        "audience": "Freelancers, boutique agencies, and WordPress WooCommerce site builders",
        "summary": "Lightweight jQuery-free WordPress Full Site Editing theme built for digital shops and agencies.",
        "features": [
            "Customize headers, product grids, and pricing tables natively in WordPress Block Editor",
            "Eliminates legacy jQuery scripts for top Core Web Vitals mobile performance",
            "Styled templates for WooCommerce product cards, cart drawers, and account tabs",
            "Accessible keyboard navigation, clean ARIA landmarks, and schema markup baked in",
        ],
        "benefits": [
            "Achieves snappy SEO page speeds on shared hosting without heavy page-builder plugins",
            "Gives non-technical store owners simple visual block editing",
        ],
        "data_collected": "Theme CSS/PHP templates store layout settings inside standard WordPress options with zero external phone-home scripts.",
        "draft_note": "No external license telemetry; pure GPL-compatible WordPress theme files.",
        "hashtags": ["#SoftsasiStore", "#WordPressTheme", "#FullSiteEditing", "#CoreWebVitals", "#WebThemes"],
    },
]

# Extra diversity variations so no two rows in train look templated/identical
OPENING_STYLES = [
    "hook_first",
    "benefit_first",
    "platform_first",
]

PROMPT_VARIANTS = [
    "official_enhance",
    "concise_aso",
]


def build_enhance_user_prompt(app: dict[str, Any], variant: str, lang_mode: str) -> str:
    if lang_mode == "banglish" and "rough_banglish" in app:
        raw_desc = app["rough_banglish"]
    elif lang_mode == "bn" and "rough_bn" in app:
        raw_desc = app["rough_bn"]
    else:
        raw_desc = app["rough_en"]

    # Always inject official OpenAiService.enhanceDescription format for >=80% rows,
    # and clean natural variations for publisher robustness
    if variant == "official_enhance":
        return (
            "You are an expert copywriter and SEO specialist.\n"
            "Your task is to optimize and enhance the following application description.\n\n"
            "Application Details:\n"
            f"- Title: {app['title']}\n"
            f"- Category: {app['category']} (Subcategory: {app['subcategory']})\n"
            "- Original Description:\n"
            f"{raw_desc}\n\n"
            "The generated description must:\n"
            "1. Clearly explain what the app does.\n"
            "2. Highlight why users need it.\n"
            "3. Describe how it benefits users.\n"
            "4. Identify the target audience.\n"
            "5. List key features and advantages in a clear, readable format (e.g., bullet points).\n"
            "6. Improve readability and SEO.\n"
            "7. Generate relevant hashtags at the very end.\n"
            "8. Preserve and incorporate all important information from the original description.\n\n"
            "The tone must be professional, engaging, and optimized for both users and search engines.\n"
            "Return ONLY the enhanced description text. Do not include any meta-introductions, greetings, "
            "or conversational prefaces (like \"Here is the enhanced description...\"). Start directly with the optimized description."
        )
    else:
        plats = ", ".join(app["platforms"])
        return (
            f"Write an SEO-optimized Softsasi Store listing description for '{app['title']}' "
            f"(Category: {app['category']} -> {app['subcategory']}, Platforms: {plats}, Pricing: {app['pricing']}).\n\n"
            f"Developer's rough notes:\n{raw_desc}\n\n"
            "Include what the product does, who needs it, concrete user benefits, readable bulleted features preserving all original facts/pricing/platforms, and relevant SEO hashtags at the end. Output ONLY the final description."
        )


def build_enhance_assistant_response(app: dict[str, Any], studio: dict[str, Any], style_idx: int) -> str:
    plats = ", ".join(app["platforms"])
    feats = list(app["features"])
    bens = list(app["benefits"])
    tags = " ".join(app["hashtags"])

    if style_idx % 3 == 0:
        intro = (
            f"**{app['title']}** by **{studio['name']}** is a dedicated **{app['subcategory']}** solution in the Softsasi Store **{app['category']}** catalog, "
            f"engineered for **{plats}** ({app['pricing']}). {app['summary']}"
        )
        why_head = "### Why You Need It & How It Helps"
        feat_head = "### Key Features & Capabilities"
        aud_head = "### Ideal Target Audience"
    elif style_idx % 3 == 1:
        intro = (
            f"Built for **{plats}**, **{app['title']}** ({app['pricing']}) delivers {app['summary'][0].lower()}{app['summary'][1:]} "
            f"Designed under the **{app['category']} · {app['subcategory']}** suite by **{studio['name']}**, it keeps every workflow fast, dependable, and intuitive."
        )
        why_head = "### User Benefits & Value"
        feat_head = "### Core Highlights"
        aud_head = "### Built Specifically For"
    else:
        intro = (
            f"Discover **{app['title']}**, a high-efficiency **{app['category']}** release ({app['subcategory']}) built for **{plats}** users and priced at **{app['pricing']}**. "
            f"{app['summary']}"
        )
        why_head = "### Why Choose " + app["title"]
        feat_head = "### Features Breakdown"
        aud_head = "### Who Should Use This"

    lines = [
        intro,
        "",
        why_head,
        *[f"- {b}." if not b.endswith(".") else f"- {b}" for b in bens],
        "",
        aud_head,
        f"{app['title']} is purpose-built for **{app['audience']}** looking for reliable {app['subcategory'].lower()} workflows on {plats}.",
        "",
        feat_head,
        *[f"- {f}." if not f.endswith(".") else f"- {f}" for f in feats],
        "",
        f"**Availability & Summary:** Published on Softsasi Store under **{app['category']} · {app['subcategory']}** for **{plats}** ({app['pricing']}).",
        "",
        tags,
    ]
    return "\n".join(lines).strip()


def build_legal_user_prompt(
    app: dict[str, Any],
    policy_type: str,
    studio: dict[str, Any],
    effective_date: str,
    include_draft: bool,
) -> str:
    if policy_type == "Privacy Policy":
        secs = PRIVACY_SECTIONS
    elif policy_type == "Terms & Conditions":
        secs = TERMS_SECTIONS
    else:
        secs = COOKIE_SECTIONS

    draft_block = f"Existing Draft / Developer Notes to Incorporate:\n{app['draft_note']}\n\n" if include_draft else ""

    plats = ", ".join(app["platforms"])
    overview = f"{app['summary']} Platforms: {plats}. Pricing: {app['pricing']}. Age Rating: {app['age_rating']}. Target Audience: {app['audience']}."

    return (
        "You are an expert technology compliance officer and legal copywriter.\n"
        f"Your task is to generate a comprehensive, modern, and legally compliant {policy_type} document in standard Markdown for this application on Softsasi Store.\n\n"
        "Application Details:\n"
        f"- Application Title: {app['title']}\n"
        f"- Category: {app['category']}\n"
        f"- Publisher / Developer: {studio['name']}\n"
        f"- Contact Email: {studio['email']}\n"
        f"- Official Website: {studio['web']}\n"
        f"- Effective Date: {effective_date}\n"
        "- App Overview & Core Features:\n"
        f"{overview}\n\n"
        f"{draft_block}"
        f"Key Clauses to Include in this {policy_type}:\n"
        f"{secs}\n\n"
        "Formatting Guidelines:\n"
        "1. Write in clean, professional Markdown. Use ## for main numbered sections, ### for subsections, clean bullet points (• or -), and bold terms.\n"
        f"2. The document must be immediately ready for publication with NO unfilled placeholders. State \"**Effective Date: {effective_date}**\". DO NOT output square bracket placeholders like \"[Effective Date: Current Date]\", \"[Insert Company Address]\", \"[Developer Name]\", or \"{{...}}\". Use the real information provided above.\n"
        "3. Tailor the specific clauses directly to the features and category described in the overview.\n"
        "4. Tone must be professional, transparent, and authoritative.\n"
        "5. Return ONLY the markdown policy text. Do not wrap in markdown code blocks (no ```markdown). Do not add conversational intros or conclusions."
    )


def build_legal_assistant_response(
    app: dict[str, Any],
    policy_type: str,
    studio: dict[str, Any],
    effective_date: str,
    include_draft: bool,
) -> str:
    title = app["title"]
    cat = app["category"]
    sub = app["subcategory"]
    dev = studio["name"]
    email = studio["email"]
    web = studio["web"]
    plats = ", ".join(app["platforms"])
    is_paid = "paid" in app["pricing"].lower() or "in-app" in app["pricing"].lower()
    is_kids = app["age_rating"] == "3+" and (cat == "Games" or sub == "Education" or "kid" in app["audience"].lower())

    draft_note_sentence = f" In accordance with publisher specifications ({app['draft_note'].rstrip('.')}), those operational commitments apply directly across all releases." if include_draft else ""

    if policy_type == "Privacy Policy":
        kids_clause = (
            f"Because **{title}** serves younger learners and carries a `{app['age_rating']}` rating, **{dev}** strictly avoids behavioral advertising, third-party ad profiling, or unnecessary personal data harvesting from children under 13 (or applicable regional consent age). Parents and guardians may review or request deletion of any stored profile data at `{email}`."
            if is_kids
            else f"**{title}** is rated `{app['age_rating']}` and does not knowingly solicit personal information from children under 13 without verifiable parental consent. If any minor's information is reported at `{email}`, we promptly remove it."
        )
        return "\n".join([
            f"# Privacy Policy for {title}",
            "",
            f"**Effective Date: {effective_date}**  ",
            f"**Publisher:** {dev} · **Platform Distribution:** Softsasi Store ({plats}) · **Contact:** `{email}`",
            "",
            f"This Privacy Policy explains how **{dev}** collects, processes, protects, and deletes data when you install or use **{title}** ({cat} / {sub}) via Softsasi Store or `{web}`.{draft_note_sentence}",
            "",
            "## 1. Information We Collect",
            f"We apply strict data minimization tailored to **{title}** (`{plats}`):",
            f"- **Application & Operational Data:** {app['data_collected']}",
            "- **Device & Technical Metadata:** Operating system version, screen resolution, app version string, and opt-in crash tracebacks used exclusively to keep builds stable.",
            "- **Order & License Metadata:** When distributed through Softsasi Store, non-card transaction verification tokens and license status markers confirm legitimate access.",
            "",
            "## 2. How We Use Information",
            f"**{dev}** processes information strictly to:",
            f"- Operate core **{sub}** features within **{title}** smoothly across {plats}.",
            "- Diagnose crashes, patch security defects, and prevent unauthorized license tampering.",
            f"- Respond directly to publisher support requests sent to `{email}`.",
            "",
            "## 3. Data Storage, Retention & Security Safeguards",
            f"Local workspaces and caches are stored on your **{plats}** environment with platform sandbox isolation. Any optional cloud or backup synchronization uses **TLS 1.3** in transit and industry-standard encryption at rest. Account and backup records are retained only while your installation remains active or as required by applicable accounting rules, and erased promptly upon deletion request.",
            "",
            "## 4. Third-Party Integrations & Analytics Services",
            f"**{title}** does **not** sell or rent user information to data brokers. Only essential infrastructure providers—such as Softsasi Store download/licensing endpoints and payment verification handlers (where `{app['pricing']}` applies)—receive strictly necessary request parameters under confidentiality obligations.",
            "",
            "## 5. User Rights & Compliance (GDPR, CCPA & Regional Laws)",
            "Depending on your jurisdiction (including GDPR in the EEA/UK and CCPA/CPRA in California), you have the right to:",
            "- **Access & Portability:** Request a readable summary or export of your stored account data.",
            "- **Correction & Erasure:** Update inaccurate profile fields or demand full deletion of stored records.",
            "- **Opt-Out & Consent Withdrawal:** Disable optional crash telemetry or remove local application data at any time without penalty.",
            "",
            "## 6. Children's Privacy",
            kids_clause,
            "",
            "## 7. Policy Revisions & Updates",
            f"Material updates to this Privacy Policy will be published on `{web}` and updated inside the **{title}** listing on Softsasi Store with a revised **Effective Date**.",
            "",
            "## 8. Contact Details & Data Controller",
            f"**Data Controller:** {dev}  ",
            f"**Support & Privacy Email:** `{email}`  ",
            f"**Official Website:** `{web}`",
        ])

    if policy_type == "Terms & Conditions":
        payment_line = (
            f"Access to **{title}** is offered under **{app['pricing']}** via Softsasi Store checkout. Refunds and billing disputes follow Softsasi Store's verification rules and applicable consumer protection laws."
            if is_paid
            else f"**{title}** is distributed under **{app['pricing']}** via Softsasi Store. Paid extensions or future commercial tiers, if introduced later, will never retroactively lock existing free local exports without clear notice."
        )
        return "\n".join([
            f"# Terms & Conditions for {title}",
            "",
            f"**Effective Date: {effective_date}**  ",
            f"**Publisher:** {dev} · **Category:** {cat} ({sub}) · **Official Website:** `{web}`",
            "",
            f"Please read these Terms & Conditions carefully before downloading, installing, or using **{title}** distributed by **{dev}** on Softsasi Store.{draft_note_sentence}",
            "",
            "## 1. Acceptance & Agreement to Terms",
            f"By downloading, installing, or accessing **{title}** on **{plats}**, you agree to be bound by these Terms & Conditions. If you accept on behalf of a business or organization, you represent that you hold authority to bind that entity.",
            "",
            "## 2. User License Grant & Permitted Usage Scope",
            f"Subject to compliance with these Terms, **{dev}** grants you a limited, non-exclusive, non-transferable, revocable license to use **{title}** for its intended **{sub}** workflows (`{app['summary']}`). {payment_line}",
            "",
            "## 3. User Account Obligations & Account Security",
            "Where features utilize a Softsasi Store account or license token, you are responsible for maintaining credential confidentiality, supplying accurate contact details, and promptly reporting suspected unauthorized access to `" + email + "`.",
            "",
            "## 4. Prohibited Activities & Acceptable Use Policy",
            "You agree **not** to:",
            f"- Reverse engineer, decompile, bypass licensing checks, or redistribute **{title}** binaries or asset packages outside permitted license terms.",
            "- Use the software to transmit malware, harvest third-party data unlawfully, or automate abusive network scraping.",
            "- Resell modified builds under confusingly similar branding claiming official endorsement from **" + dev + "**.",
            "",
            "## 5. Intellectual Property & Software Ownership",
            f"All source code, UI layouts, trademarks, icons, and documentation inside **{title}** remain the exclusive intellectual property of **{dev}** and its licensors. You retain full ownership of the original projects, files, and content you create using **{title}**.",
            "",
            "## 6. Disclaimers, \"AS IS\" Warranty Clause & Limitation of Liability",
            f"**{title}** is provided on an **\"AS IS\" and \"AS AVAILABLE\"** basis without express or implied warranties of merchantability, uninterrupted uptime, or fitness for a particular regulatory purpose. To the maximum extent permitted by law, **{dev}** shall not be liable for indirect, incidental, or consequential damages (including data loss or business interruption) arising from software usage; aggregate direct liability shall not exceed the amount you paid for **{title}** during the prior 12 months.",
            "",
            "## 7. Termination & Suspension of Access",
            f"**{dev}** may suspend or terminate license access immediately if you materially breach the Acceptable Use or Intellectual Property clauses. Upon termination, you must cease distribution and remove licensed copies, though you retain access to your own exported local files.",
            "",
            "## 8. Governing Law & Dispute Resolution",
            f"These Terms are governed by the applicable laws of the jurisdiction in which **{dev}** operates, without regard to conflict-of-law principles. Both parties agree to attempt good-faith informal resolution via `{email}` for at least 30 days before initiating formal proceedings.",
            "",
            "## 9. Amendments & Updates to Terms",
            f"We may update these Terms as **{title}** evolves on **{plats}**. Continued use after the updated **Effective Date ({effective_date})** constitutes acceptance of the revised Terms.",
            "",
            "## 10. Support & Contact Information",
            f"**Publisher:** {dev}  ",
            f"**Email:** `{email}`  ",
            f"**Website:** `{web}`",
        ])

    # Cookie Policy
    return "\n".join([
        f"# Cookie Policy for {title}",
        "",
        f"**Effective Date: {effective_date}**  ",
        f"**Publisher:** {dev} · **Application:** {title} ({cat}) · **Contact:** `{email}`",
        "",
        f"This Cookie Policy explains how **{title}** (`{plats}`) and its companion pages at `{web}` utilize browser cookies, LocalStorage, and IndexedDB storage mechanisms.{draft_note_sentence}",
        "",
        "## 1. What Are Cookies & Browser / Local Storage",
        "Cookies are small text identifiers placed by a browser when visiting web interfaces, while **LocalStorage** and **IndexedDB** allow web and hybrid applications to save offline state and user preferences directly on your device without transmitting them on every HTTP request.",
        "",
        "## 2. Purpose & Categories of Cookies Used",
        f"We organize storage technologies used around **{title}** into four clear categories:",
        "- **Strictly Necessary:** Essential session tokens, security CSRF checks, and license verification flags required for core functionality.",
        "- **Preferences:** UI settings such as dark/light theme selection, language toggles, and workspace layout state.",
        "- **Analytics:** Aggregate, privacy-respecting error counts or download telemetry (where enabled) to measure build stability.",
        "- **Performance:** Local asset and response caching to ensure snappy startup across desktop and mobile browsers.",
        "",
        "## 3. Specific Cookies & Telemetry Utilized in the Application",
        f"Depending on whether you run **{title}** on **{plats}**:",
        f"- **Data Scope:** {app['data_collected']}",
        "- **`softsasi_theme` / UI Preference Keys:** Saved locally in LocalStorage so your display configuration persists cleanly between launches.",
        "- **Authentication & Checkout State (if applicable):** Temporary secure tokens handled during Softsasi Store login or `" + app["pricing"] + "` checkout verification.",
        "",
        "## 4. Third-Party Analytics & Tracking Technologies",
        f"**{dev}** does **not** load cross-site advertising pixels or behavioral retargeting trackers inside **{title}**. If deployed web pages use external checkout redirects or hosting CDNs, those providers operate strictly under their own security cookies.",
        "",
        "## 5. How Users Can Manage, Block, or Delete Cookies",
        "You stay in full control of local storage and cookies:",
        "- **Browser Controls:** Clear or block cookies and site data anytime via Chrome, Firefox, Edge, or Safari privacy settings.",
        "- **App Storage Reset:** Clear application cache/storage from your operating system settings (Android App Info / Windows AppData) to reset local preferences.",
        "- Note that disabling **Strictly Necessary** storage may prevent authenticated sign-in or offline draft persistence from functioning.",
        "",
        "## 6. Policy Updates & Notification",
        f"Whenever storage mechanisms change in future **{title}** updates, **{dev}** updates this document on `{web}` and Softsasi Store with a refreshed **Effective Date**.",
        "",
        "## 7. Contact Details for Privacy Inquiries",
        f"**Publisher:** {dev}  ",
        f"**Privacy Email:** `{email}`  ",
        f"**Website:** `{web}`",
    ])


# ---------------------------------------------------------------------------
# Strict Validation
# ---------------------------------------------------------------------------
FORBIDDEN_BRACKET_RE = re.compile(
    r"\[(?:Insert|Effective Date|Current Date|Company|Developer|Your |Date|Email|URL|App Name|Address)[^\]]*\]|\{[A-Za-z_]{2,}\}",
    re.IGNORECASE,
)
META_PREFACE_RE = re.compile(r"^\s*(Here is|Sure[,!]|Certainly|Below is|Of course)", re.IGNORECASE)


def validate_row(row: dict[str, Any], expected_task: str) -> None:
    msgs = row["messages"]
    assert len(msgs) == 3
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    sys_msg, user_msg, asst_msg = msgs[0]["content"], msgs[1]["content"], msgs[2]["content"]
    total_chars = len(sys_msg) + len(user_msg) + len(asst_msg)
    assert total_chars <= MAX_ROW_CHARS, f"Row exceeds {MAX_ROW_CHARS} chars: {total_chars}"
    assert "```" not in asst_msg, "Code fence found in assistant output"
    assert not META_PREFACE_RE.search(asst_msg), f"Meta preface detected: {asst_msg[:80]}"
    assert not FORBIDDEN_BRACKET_RE.search(asst_msg), f"Placeholder found in output: {asst_msg[:200]}"
    assert row["meta"]["category"] in {"Apps", "Games", "Websites", "Assets", "Themes", "Plugins"}
    assert expected_task == row["meta"]["task"]

    if expected_task == "enhance_description":
        assert "#" in asst_msg.splitlines()[-1], f"Missing trailing hashtags: {asst_msg[-100:]}"
        assert "\n- " in asst_msg, "Missing readable bullet list in enhanced description"
    elif expected_task == "generate_legal_policy":
        assert "## 1." in asst_msg and "## 2." in asst_msg
        assert "**Effective Date:" in asst_msg
        assert row["meta"]["developer"] in asst_msg
        assert row["meta"]["app_title"] in asst_msg


def generate_split(catalog: list[dict[str, Any]], studios: list[dict[str, Any]], enhance_n: int, legal_n: int, split_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str, str, bool]] = set()

    # 1. Generate ASO Enhance examples balanced evenly across all 6 Store categories
    cats = ["Apps", "Games", "Websites", "Assets", "Themes", "Plugins"]
    by_cat = {c: [a for a in catalog if a["category"] == c] for c in cats}
    per_cat = enhance_n // len(cats)

    idx = 0
    for cat in cats:
        pool = by_cat[cat]
        assert pool, f"No catalog apps in {split_name} for {cat}"
        count_for_cat = 0
        while count_for_cat < per_cat:
            app = pool[count_for_cat % len(pool)]
            studio = studios[(idx + count_for_cat) % len(studios)]
            # Cycle rough input languages and prompt styles
            lang_choices = ["en"]
            if "rough_banglish" in app:
                lang_choices.append("banglish")
            if "rough_bn" in app:
                lang_choices.append("bn")
            lang_mode = lang_choices[(idx // len(pool)) % len(lang_choices)]
            variant = "official_enhance" if (idx % 5 != 4) else "concise_aso"
            sig = ("enhance", app["title"], studio["name"], lang_mode, variant == "official_enhance")
            if sig in seen_pairs:
                studio = studios[(idx + count_for_cat + 1) % len(studios)]
                variant = "official_enhance" if count_for_cat % 2 == 0 else "concise_aso"
            seen_pairs.add(("enhance", app["title"], studio["name"], f"{lang_mode}_{idx}", variant == "official_enhance"))

            user_prompt = build_enhance_user_prompt(app, variant, lang_mode)
            asst_resp = build_enhance_assistant_response(app, studio, idx)
            row = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": asst_resp},
                ],
                "meta": {
                    "split": split_name,
                    "task": "enhance_description",
                    "category": app["category"],
                    "subcategory": app["subcategory"],
                    "app_title": app["title"],
                    "developer": studio["name"],
                    "lang": lang_mode,
                    "variant": variant,
                },
            }
            validate_row(row, "enhance_description")
            rows.append(row)
            count_for_cat += 1
            idx += 1

    # 2. Generate Legal Policy examples balanced across Privacy / Terms / Cookie
    policy_types = ["Privacy Policy", "Terms & Conditions", "Cookie Policy"]
    per_policy = legal_n // len(policy_types)
    for p_idx, policy_type in enumerate(policy_types):
        for j in range(per_policy):
            app = catalog[(j * 5 + p_idx) % len(catalog)]
            studio = studios[(j + p_idx * 3) % len(studios)]
            eff_date = DATES[(j + p_idx) % len(DATES)]
            include_draft = (j % 3 == 0)
            user_prompt = build_legal_user_prompt(app, policy_type, studio, eff_date, include_draft)
            asst_resp = build_legal_assistant_response(app, policy_type, studio, eff_date, include_draft)
            row = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": asst_resp},
                ],
                "meta": {
                    "split": split_name,
                    "task": "generate_legal_policy",
                    "policy_type": policy_type,
                    "include_draft": include_draft,
                    "category": app["category"],
                    "subcategory": app["subcategory"],
                    "app_title": app["title"],
                    "developer": studio["name"],
                    "lang": "en",
                },
            }
            validate_row(row, "generate_legal_policy")
            rows.append(row)

    RNG.shuffle(rows)
    return rows


def main() -> None:
    train_rows = generate_split(TRAIN_CATALOG, TRAIN_STUDIOS, enhance_n=240, legal_n=360, split_name="train")
    eval_rows = generate_split(EVAL_CATALOG, EVAL_STUDIOS, enhance_n=24, legal_n=36, split_name="validation")

    assert len(train_rows) == TARGET_TRAIN
    assert len(eval_rows) == TARGET_EVAL

    # Zero entity/title overlap check
    train_titles = {r["meta"]["app_title"] for r in train_rows}
    eval_titles = {r["meta"]["app_title"] for r in eval_rows}
    train_devs = {r["meta"]["developer"] for r in train_rows}
    eval_devs = {r["meta"]["developer"] for r in eval_rows}
    assert not (train_titles & eval_titles), f"App title leak: {train_titles & eval_titles}"
    assert not (train_devs & eval_devs), f"Developer leak: {train_devs & eval_devs}"

    # Write clean Unsloth Studio ChatML JSONL (`messages` key only for Studio simplicity;
    # keep full metadata summary printed below)
    for path, rows in [(TRAIN_PATH, train_rows), (EVAL_PATH, eval_rows)]:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")

    def summarize(rows: list[dict[str, Any]], label: str) -> None:
        lens = [sum(len(m["content"]) for m in r["messages"]) for r in rows]
        enh = sum(1 for r in rows if r["meta"]["task"] == "enhance_description")
        leg = sum(1 for r in rows if r["meta"]["task"] == "generate_legal_policy")
        bng = sum(1 for r in rows if r["meta"]["lang"] in ("bn", "banglish"))
        print(f"{label}: {len(rows)} rows (enhance={enh}, legal={leg}, bn/banglish={bng}) | chars min={min(lens)}, avg={sum(lens)//len(lens)}, max={max(lens)} (~{max(lens)//4} est tok)")

    summarize(train_rows, "TRAIN")
    summarize(eval_rows, "EVAL")
    print("Zero app/developer overlap verified!")
    print("Files written:", TRAIN_PATH, EVAL_PATH)


if __name__ == "__main__":
    main()
