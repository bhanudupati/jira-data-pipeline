"""
Jira Issues - Data Preprocessing Pipeline
==========================================
Run this script from PowerShell:
    python preprocess_jira.py

Input:  C:\\Users\\Dell\\Desktop\\DATA\\jira_issues.csv
Output: C:\\Users\\Dell\\Desktop\\DATA\\jira_cleaned.xlsx
"""

import pandas as pd
import numpy as np

INPUT_PATH  = r"C:\Users\Dell\Desktop\DATA\jira_issues.csv"
OUTPUT_PATH = r"C:\Users\Dell\Desktop\DATA\jira_cleaned.xlsx"
SAMPLE_ROWS = 10000  # Change to None to process the full 700k rows (slow!)

# ─────────────────────────────────────────
# STEP 1: LOAD
# ─────────────────────────────────────────
print("=" * 55)
print("  JIRA ISSUES — PREPROCESSING PIPELINE")
print("=" * 55)

print("\n[1/7] Loading data...")
df = pd.read_csv(INPUT_PATH, nrows=SAMPLE_ROWS, low_memory=False)
print(f"      Loaded: {df.shape[0]} rows × {df.shape[1]} columns")

# ─────────────────────────────────────────
# STEP 2: DROP USELESS COLUMNS
# ─────────────────────────────────────────
print("\n[2/7] Dropping low-value columns...")
cols_to_drop = ["description", "key", "reporter_id", "assignee_id"]
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
print(f"      Dropped: {cols_to_drop}")
print(f"      Remaining columns: {df.columns.tolist()}")

# ─────────────────────────────────────────
# STEP 3: FIX DATE COLUMNS
# ─────────────────────────────────────────
print("\n[3/7] Parsing date columns...")
date_cols = ["created", "resolved", "updated"]
for col in date_cols:
    df[col] = pd.to_datetime(df[col], errors="coerce")
    null_count = df[col].isna().sum()
    print(f"      {col}: parsed ✓  ({null_count} nulls)")

# ─────────────────────────────────────────
# STEP 4: HANDLE MISSING VALUES
# ─────────────────────────────────────────
print("\n[4/7] Handling missing values...")

# priority: 26% missing → fill with 'Unknown'
df["priority"] = df["priority"].fillna("Unknown")
print(f"      priority nulls filled with 'Unknown'")

# resolution: missing means issue is still open
df["resolution"] = df["resolution"].fillna("Unresolved")
print(f"      resolution nulls filled with 'Unresolved'")

# resolved date: missing = not yet resolved, leave as NaT (already handled)
print(f"      resolved date: NaT left as-is (means still open)")

print(f"      Remaining nulls: {df.isna().sum().sum()}")

# ─────────────────────────────────────────
# STEP 5: CLEAN & CONSOLIDATE CATEGORIES
# ─────────────────────────────────────────
print("\n[5/7] Standardizing categories...")

# --- STATUS: consolidate near-duplicates ---
status_map = {
    "Closed":             "Closed",
    "Resolved":           "Closed",       # treat as same end-state
    "Open":               "Open",
    "Reopened":           "Reopened",
    "In Progress":        "In Progress",
    "Coding In Progress": "In Progress",  # merge
    "Pull Request Sent":  "In Progress",  # merge
}
df["status"] = df["status"].map(status_map).fillna(df["status"])
print(f"      status values: {df['status'].unique().tolist()}")

# --- RESOLUTION: consolidate near-duplicates ---
resolution_map = {
    "Fixed":                    "Fixed",
    "Done":                     "Fixed",          # merge
    "Won't Fix":                "Won't Fix",
    "Duplicate":                "Duplicate",
    "Duplicate Issue":          "Duplicate",      # merge
    "Cannot Reproduce":         "Cannot Reproduce",
    "Cannot Reproduce Bug":     "Cannot Reproduce", # merge
    "Incomplete":               "Incomplete",
    "Incomplete Description":   "Incomplete",     # merge
    "Resolved at Apache":       "Fixed",          # merge
    "Not A Bug":                "Not A Bug",
    "Rejected":                 "Rejected",
    "Out of Date":              "Out of Date",
    "Deferred":                 "Deferred",
    "Partially Completed":      "Partially Completed",
    "Migrated to another ITS":  "Other",
    "Unresolved":               "Unresolved",
}
df["resolution"] = df["resolution"].map(resolution_map).fillna("Other")
print(f"      resolution values: {df['resolution'].unique().tolist()}")

# --- TYPE: consolidate near-duplicates ---
type_map = {
    "Bug":               "Bug",
    "Task":              "Task",
    "Feature Request":   "Feature Request",
    "New Feature":       "Feature Request",  # merge
    "Improvement":       "Improvement",
    "Enhancement":       "Improvement",      # merge
    "Wish":              "Improvement",      # merge
    "Sub-task":          "Task",             # merge
    "Documentation":     "Documentation",
    "Component  Upgrade":"Component Upgrade",# fix typo/spacing
    "Component Upgrade": "Component Upgrade",
    "Test":              "Other",
    "Patch":             "Other",
    "Support Patch":     "Other",
    "Quality Risk":      "Other",
}
df["type"] = df["type"].map(type_map).fillna("Other")
print(f"      type values: {df['type'].unique().tolist()}")

# --- PRIORITY: standardize casing ---
df["priority"] = df["priority"].str.strip().str.title()
print(f"      priority values: {df['priority'].unique().tolist()}")

# ─────────────────────────────────────────
# STEP 6: FEATURE ENGINEERING
# ─────────────────────────────────────────
print("\n[6/7] Engineering new features...")

# Resolution time in days (created → resolved)
df["resolution_days"] = (df["resolved"] - df["created"]).dt.days
df["resolution_days"] = df["resolution_days"].clip(lower=0)
print(f"      resolution_days: derived ✓")

# Is still open (no resolved date)
df["is_open"] = df["resolved"].isna()
print(f"      is_open: {df['is_open'].sum()} open issues ✓")

# Created month/year for time-series charts
df["created_year"]       = df["created"].dt.year
df["created_month"]      = df["created"].dt.month
df["created_month_year"] = df["created"].dt.to_period("M").astype(str)
print(f"      created_year, created_month, created_month_year: derived ✓")

# Priority bucket (for ordering in charts)
priority_order = {
    "Blocker":  1,
    "Critical": 2,
    "Major":    3,
    "Minor":    4,
    "Trivial":  5,
    "Optional": 6,
    "Unknown":  7,
}
df["priority_rank"] = df["priority"].map(priority_order).fillna(7).astype(int)
print(f"      priority_rank: derived ✓")

# Resolution speed bucket
def resolution_bucket(days):
    if pd.isna(days):     return "Unresolved"
    if days <= 1:         return "Same Day (≤1d)"
    if days <= 7:         return "Fast (2-7d)"
    if days <= 30:        return "Normal (8-30d)"
    if days <= 90:        return "Slow (31-90d)"
    return "Very Slow (90d+)"

df["resolution_speed"] = df["resolution_days"].apply(resolution_bucket)
print(f"      resolution_speed: derived ✓")

# ─────────────────────────────────────────
# STEP 7: EXPORT
# ─────────────────────────────────────────
print("\n[7/7] Exporting cleaned data...")
df.to_excel(OUTPUT_PATH, index=False)

print(f"\n{'='*55}")
print(f"  ✅ DONE! Cleaned file saved to:")
print(f"  {OUTPUT_PATH}")
print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"{'='*55}")

print("\n📊 Final column overview:")
for col in df.columns:
    dtype    = str(df[col].dtype)
    n_unique = df[col].nunique()
    nulls    = df[col].isna().sum()
    print(f"  {col:<22} dtype={dtype:<20} unique={n_unique:<6} nulls={nulls}")
